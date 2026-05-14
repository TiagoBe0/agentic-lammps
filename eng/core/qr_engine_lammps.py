"""Renderer of LAMMPS input scripts from Jinja2 templates.

Two-stage workflow:
    1) prep   -> renders templates_lammps/in.prep_nanowire.j2  -> in.prep_nanowire
    2) spike  -> renders templates_lammps/in.ttm_spike.j2      -> in.ttm_spike

Usage (programmatic):
    from eng.core.qr_engine_lammps import render_workflow
    render_workflow("params/nanowire_v9_default.json", out_dir="runs/v9_repro")

Usage (CLI):
    python -m eng.core.qr_engine_lammps params/nanowire_v9_default.json runs/v9_repro
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_DIR = REPO_ROOT / "templates_lammps"

PREP_TEMPLATE = "in.prep_nanowire.j2"
SPIKE_TEMPLATE = "in.ttm_spike.j2"


def _env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        undefined=StrictUndefined,
        keep_trailing_newline=True,
        trim_blocks=False,
        lstrip_blocks=False,
    )


def render(template_name: str, params: dict, output_path: Path) -> Path:
    env = _env()
    tpl = env.get_template(template_name)
    rendered = tpl.render(**params)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered)
    return output_path


def render_workflow(params_file: str | Path, out_dir: str | Path) -> dict[str, Path]:
    """Render both stages from a single params JSON.

    The JSON must have top-level keys 'prep' and 'spike' with the params each
    template needs. A 'shared' key (optional) is merged into both.
    """
    params_path = Path(params_file)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with params_path.open() as f:
        cfg = json.load(f)

    shared = cfg.get("shared", {})
    prep_params = {**shared, **cfg.get("prep", {})}
    spike_params = {**shared, **cfg.get("spike", {})}

    prep_out = render(PREP_TEMPLATE, prep_params, out / "in.prep_nanowire")
    spike_out = render(SPIKE_TEMPLATE, spike_params, out / "in.ttm_spike")

    # Stage the potential file next to the inputs so LAMMPS finds it via the
    # relative `pair_coeff * * <name>` line.
    pot_src = shared.get("potential_path") or cfg.get("potential_path")
    if pot_src:
        src = (REPO_ROOT / pot_src).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"potential_path not found: {src}")
        shutil.copy2(src, out / src.name)

    return {"prep": prep_out, "spike": spike_out, "out_dir": out}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render LAMMPS inputs from JSON params.")
    parser.add_argument("params", help="Path to params JSON (with 'prep' and 'spike' keys).")
    parser.add_argument("out_dir", help="Directory where in.* files are written.")
    args = parser.parse_args(argv)

    paths = render_workflow(args.params, args.out_dir)
    for k, v in paths.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
