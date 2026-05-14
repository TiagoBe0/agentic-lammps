"""LAMMPS workflow orchestrator built on top of eng.fsm.

States:
    init -> render_prep -> run_prep -> parse_prep
         -> render_spike -> run_spike -> parse_spike
         -> analyze -> done

Any failure transitions to 'failed' with the error captured in ctx.error.

Usage (programmatic):
    import asyncio
    from eng.core.lammps_orchestrator import run_workflow
    summary = asyncio.run(run_workflow("params/nanowire_smoketest.json", "runs/smoketest_fsm"))

Usage (CLI):
    python -m eng.core.lammps_orchestrator params/nanowire_smoketest.json runs/smoketest_fsm
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eng.core.qr_engine_lammps import render_workflow
from eng.core.lammps_parser import parse_log, parse_ave_chunk, collect_te_grid_series
from eng.fsm.state_machine_module import FiniteStateMachine, WorkflowEvent


REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class WorkflowContext:
    """Mutable state shared across FSM callbacks."""
    params_file: Path
    out_dir: Path
    np: int = 8
    lmp_cmd: list[str] = field(default_factory=lambda: ["mpirun", "-np", "8", "lmp"])
    # populated as the workflow progresses:
    rendered: dict[str, Path] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    physics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    history: list[str] = field(default_factory=list)


def _log(ctx: WorkflowContext, msg: str) -> None:
    print(f"[fsm] {msg}", flush=True)
    ctx.history.append(msg)


def _run_lmp(ctx: WorkflowContext, in_file: Path, log_file: Path,
             required_outputs: list[Path] | None = None) -> int:
    """Run LAMMPS. Returns rc. Tolerates rc != 0 if the log shows physical completion
    and all required output files exist (workaround for known shutdown segfaults in
    some LAMMPS builds; see memory: reference_run_workflow)."""
    cmd = [*ctx.lmp_cmd, "-in", in_file.name, "-log", log_file.name]
    _log(ctx, f"exec: {' '.join(cmd)}  (cwd={in_file.parent})")
    proc = subprocess.run(cmd, cwd=in_file.parent, capture_output=True, text=True)
    if proc.returncode == 0:
        return 0
    # Soft-success check: log must contain a final 'Loop time' AND all required
    # outputs must exist.
    log_text = log_file.read_text() if log_file.is_file() else ""
    has_loop = "Loop time of" in log_text
    missing = [p for p in (required_outputs or []) if not p.is_file()]
    if has_loop and not missing:
        _log(ctx, f"LAMMPS rc={proc.returncode} but outputs are complete — treating as success (known shutdown segfault).")
        return proc.returncode
    tail = (proc.stdout + proc.stderr).splitlines()[-15:]
    raise RuntimeError(f"LAMMPS failed (rc={proc.returncode}), missing={[p.name for p in missing]}:\n" + "\n".join(tail))


def build_fsm(ctx: WorkflowContext) -> FiniteStateMachine:
    fsm = FiniteStateMachine()

    async def on_init():
        _log(ctx, f"init: params={ctx.params_file}  out_dir={ctx.out_dir}")
        ctx.out_dir.mkdir(parents=True, exist_ok=True)

    async def on_render_prep():
        t0 = time.perf_counter()
        paths = render_workflow(ctx.params_file, ctx.out_dir)
        ctx.rendered.update({k: v for k, v in paths.items() if isinstance(v, Path)})
        ctx.timings["render"] = time.perf_counter() - t0
        _log(ctx, f"render OK ({ctx.timings['render']:.2f}s): prep={ctx.rendered['prep'].name}, spike={ctx.rendered['spike'].name}")

    async def on_run_prep():
        t0 = time.perf_counter()
        log_path = ctx.out_dir / "log.prep"
        data_out = ctx.out_dir / Path(_get_param(ctx, "prep", "data_out")).name
        _run_lmp(ctx, ctx.rendered["prep"], log_path, required_outputs=[data_out])
        ctx.timings["run_prep"] = time.perf_counter() - t0
        _log(ctx, f"run_prep OK ({ctx.timings['run_prep']:.1f}s)")

    async def on_parse_prep():
        blocks = parse_log(ctx.out_dir / "log.prep")
        if not blocks:
            raise RuntimeError("log.prep had no thermo blocks")
        last = blocks[-1]
        ctx.physics["prep"] = {
            "n_blocks": len(blocks),
            "final_temp_K": float(last.iloc[-1].get("Temp", float("nan"))),
            "final_pe_eV": float(last.iloc[-1].get("PotEng", float("nan"))),
            "atoms": int(last.iloc[-1].get("Atoms", -1)) if "Atoms" in last.columns else None,
        }
        data_out = ctx.out_dir / Path(_get_param(ctx, "prep", "data_out")).name
        if not data_out.is_file():
            raise RuntimeError(f"prep did not produce expected data file: {data_out.name}")
        _log(ctx, f"parse_prep OK: final T={ctx.physics['prep']['final_temp_K']:.1f} K, pe={ctx.physics['prep']['final_pe_eV']:.4f} eV")

    async def on_render_spike():
        # Spike was already rendered in on_render_prep; nothing to do, but kept as a state
        # so the FSM has the discrete stage and can be re-entered for parameter sweeps later.
        _log(ctx, "render_spike: already rendered in render_prep step")

    async def on_run_spike():
        t0 = time.perf_counter()
        log_path = ctx.out_dir / "log.ttm"
        # Require post-capillary data (written before any potential shutdown segfault).
        post_cap = ctx.out_dir / _get_param(ctx, "spike", "data_post_capillary", default="data.post_capillary")
        _run_lmp(ctx, ctx.rendered["spike"], log_path, required_outputs=[post_cap])
        ctx.timings["run_spike"] = time.perf_counter() - t0
        _log(ctx, f"run_spike OK ({ctx.timings['run_spike']:.1f}s)")

    async def on_parse_spike():
        blocks = parse_log(ctx.out_dir / "log.ttm")
        import pandas as pd
        ttm_rows = pd.concat([b for b in blocks if "c_Ttrack" in b.columns]) if blocks else pd.DataFrame()

        ke_spike_path = ctx.out_dir / _get_param(ctx, "spike", "ke_profile_spike_file", default="ke_perfil_spike.dat")
        ke_cool_path = ctx.out_dir / _get_param(ctx, "spike", "ke_profile_cool_file", default="ke_perfil_cool.dat")
        ke_spike, _ = parse_ave_chunk(ke_spike_path)
        ke_cool, _ = parse_ave_chunk(ke_cool_path)

        te_pattern = ctx.out_dir / _get_param(ctx, "spike", "te_grid_pattern", default="Te_grid.*.dump").replace("*", "*")
        te_series = collect_te_grid_series(te_pattern)

        ctx.physics["spike"] = {
            "n_thermo_blocks": len(blocks),
            "max_Ttrack_K": float(ttm_rows["c_Ttrack"].max()) if len(ttm_rows) else None,
            "max_v_ke_max_eV": float(ttm_rows["v_ke_max"].max()) if "v_ke_max" in ttm_rows.columns else None,
            "ke_spike_peak_eV_per_atom": float(ke_spike["c_keAtom"].max()) if len(ke_spike) else None,
            "ke_spike_n_timesteps": int(ke_spike["timestep"].nunique()) if len(ke_spike) else 0,
            "ke_cool_n_timesteps": int(ke_cool["timestep"].nunique()) if len(ke_cool) else 0,
            "te_grid_n_dumps": len(te_series),
            "te_grid_max_K": max((g["data"].max() for g in te_series.values()), default=None),
        }
        _log(ctx, f"parse_spike OK: max Ttrack={ctx.physics['spike']['max_Ttrack_K']}, ke peak={ctx.physics['spike']['ke_spike_peak_eV_per_atom']:.3f} eV/atom, Te_grid dumps={ctx.physics['spike']['te_grid_n_dumps']}")

    async def on_analyze():
        summary = {
            "params_file": str(ctx.params_file),
            "out_dir": str(ctx.out_dir),
            "rendered": {k: str(v) for k, v in ctx.rendered.items()},
            "timings_s": ctx.timings,
            "physics": ctx.physics,
        }
        summary_path = ctx.out_dir / "workflow_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2, default=str))
        _log(ctx, f"analyze OK: summary -> {summary_path}")

    async def on_done():
        _log(ctx, "workflow done")

    async def on_failed():
        _log(ctx, f"workflow FAILED: {ctx.error}")

    fsm.add_state("init", on_enter=on_init)
    fsm.add_state("render_prep", on_enter=on_render_prep)
    fsm.add_state("run_prep", on_enter=on_run_prep)
    fsm.add_state("parse_prep", on_enter=on_parse_prep)
    fsm.add_state("render_spike", on_enter=on_render_spike)
    fsm.add_state("run_spike", on_enter=on_run_spike)
    fsm.add_state("parse_spike", on_enter=on_parse_spike)
    fsm.add_state("analyze", on_enter=on_analyze)
    fsm.add_state("done", on_enter=on_done)
    fsm.add_state("failed", on_enter=on_failed)

    chain = ["init", "render_prep", "run_prep", "parse_prep",
             "render_spike", "run_spike", "parse_spike", "analyze", "done"]
    for a, b in zip(chain, chain[1:]):
        fsm.add_transition(a, b, WorkflowEvent.NEXT.name)
        fsm.add_transition(a, "failed", WorkflowEvent.ERROR.name)

    fsm.set_initial_state("init")
    return fsm


def _get_param(ctx: WorkflowContext, section: str, key: str, default: Any = None) -> Any:
    with ctx.params_file.open() as f:
        cfg = json.load(f)
    return cfg.get(section, {}).get(key, default)


async def run_workflow(params_file: str | Path, out_dir: str | Path,
                       np: int = 8, lmp_cmd: list[str] | None = None) -> dict:
    ctx = WorkflowContext(
        params_file=Path(params_file).resolve(),
        out_dir=Path(out_dir).resolve(),
        np=np,
        lmp_cmd=lmp_cmd or ["mpirun", "-np", str(np), "lmp"],
    )
    fsm = build_fsm(ctx)
    # Enter initial state explicitly
    await fsm._call_callback(fsm.current_state.on_enter)

    chain = ["render_prep", "run_prep", "parse_prep",
             "render_spike", "run_spike", "parse_spike", "analyze", "done"]
    for _ in chain:
        try:
            await fsm.trigger(WorkflowEvent.NEXT.name)
        except Exception as exc:
            ctx.error = f"{type(exc).__name__}: {exc}"
            await fsm.jump_to_state("failed")
            break

    return {
        "final_state": fsm.current_state_name,
        "timings_s": ctx.timings,
        "physics": ctx.physics,
        "error": ctx.error,
        "history": ctx.history,
        "out_dir": str(ctx.out_dir),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the LAMMPS nanowire+TTM workflow via FSM.")
    ap.add_argument("params", help="Path to params JSON.")
    ap.add_argument("out_dir", help="Directory for rendered inputs and outputs.")
    ap.add_argument("--np", type=int, default=8, help="MPI ranks (default 8).")
    ap.add_argument("--lmp", default=None, help="Custom LAMMPS command, e.g. 'mpirun -np 8 lmp'.")
    args = ap.parse_args(argv)

    lmp_cmd = args.lmp.split() if args.lmp else None
    result = asyncio.run(run_workflow(args.params, args.out_dir, np=args.np, lmp_cmd=lmp_cmd))
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["final_state"] == "done" else 1


if __name__ == "__main__":
    sys.exit(main())
