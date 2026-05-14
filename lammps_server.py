"""Standalone FastAPI server for the LAMMPS nanowire+TTM workflow.

Endpoints:
    GET  /                   -> dashboard HTML
    GET  /api/runs           -> list of runs (with summary if available)
    GET  /api/runs/{name}    -> single-run detail (summary + tail of logs)
    GET  /api/params         -> list of params JSON files
    POST /api/launch         -> start a new workflow run (background)
    GET  /api/launch/{run_id}/log  -> tail of stdout for a launched run

Run with:
    python lammps_server.py
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from eng.core import lammps_kg

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
PARAMS_DIR = ROOT / "params"
LMP_BIN = os.environ.get("LMP_BIN", "/home/santi/miniconda3/envs/lammps_md/bin/lmp")
MPI_BIN = os.environ.get("MPI_BIN", "/home/santi/miniconda3/envs/lammps_md/bin/mpirun")
NP_DEFAULT = int(os.environ.get("LAMMPS_NP", "8"))

app = FastAPI(title="LAMMPS Workflow")
templates = Jinja2Templates(directory=str(ROOT / "templates"))
app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")

# In-memory registry of active launches.
launches: dict[str, dict] = {}


class LaunchRequest(BaseModel):
    params_file: str  # e.g. "params/nanowire_smoketest.json"
    run_name: str | None = None
    np: int | None = None


@app.get("/")
async def index(request: Request):
    return templates.TemplateResponse("lammps_app.html", {"request": request})


@app.get("/api/runs")
async def list_runs() -> dict:
    if not RUNS_DIR.is_dir():
        return {"runs": []}
    out = []
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not d.is_dir():
            continue
        summary_path = d / "workflow_summary.json"
        entry = {
            "name": d.name,
            "path": str(d.relative_to(ROOT)),
            "modified": datetime.fromtimestamp(d.stat().st_mtime).isoformat(timespec="seconds"),
            "has_summary": summary_path.is_file(),
        }
        if summary_path.is_file():
            try:
                entry["summary"] = json.loads(summary_path.read_text())
            except Exception:
                pass
        out.append(entry)
    return {"runs": out}


@app.get("/api/runs/{name}")
async def run_detail(name: str) -> dict:
    run_dir = RUNS_DIR / name
    if not run_dir.is_dir():
        raise HTTPException(404, f"run not found: {name}")
    detail: dict = {"name": name, "path": str(run_dir.relative_to(ROOT))}
    summary_path = run_dir / "workflow_summary.json"
    if summary_path.is_file():
        detail["summary"] = json.loads(summary_path.read_text())
    # Tail of logs (last 50 lines each)
    for log_name in ("log.prep", "log.ttm"):
        p = run_dir / log_name
        if p.is_file():
            lines = p.read_text().splitlines()
            detail.setdefault("logs", {})[log_name] = {
                "size_bytes": p.stat().st_size,
                "n_lines": len(lines),
                "tail": "\n".join(lines[-50:]),
            }
    # List of dump files (just counts and patterns)
    dump_groups: dict[str, int] = {}
    for f in run_dir.iterdir():
        if f.is_file() and ("dump-" in f.name or f.name.startswith("Te_grid")):
            key = f.name.split(".")[0] if "Te_grid" in f.name else f.name.split(".")[0]
            dump_groups[key] = dump_groups.get(key, 0) + 1
    if dump_groups:
        detail["dumps"] = dump_groups
    return detail


@app.get("/api/params")
async def list_params() -> dict:
    if not PARAMS_DIR.is_dir():
        return {"params": []}
    items = []
    for p in sorted(PARAMS_DIR.glob("*.json")):
        try:
            cfg = json.loads(p.read_text())
            items.append({
                "file": str(p.relative_to(ROOT)),
                "name": p.stem,
                "description": cfg.get("_description", ""),
            })
        except Exception as exc:
            items.append({"file": str(p.relative_to(ROOT)), "name": p.stem, "error": str(exc)})
    return {"params": items}


@app.post("/api/launch")
async def launch(req: LaunchRequest) -> dict:
    params_path = (ROOT / req.params_file).resolve()
    if not params_path.is_file():
        raise HTTPException(400, f"params file not found: {req.params_file}")
    run_name = req.run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    out_dir = RUNS_DIR / run_name
    np = req.np or NP_DEFAULT

    launch_id = uuid.uuid4().hex[:8]
    cmd = [
        sys.executable, "-m", "eng.core.lammps_orchestrator",
        str(params_path), str(out_dir),
        "--lmp", f"{MPI_BIN} -np {np} {LMP_BIN}",
    ]
    log_path = ROOT / f".lammps_launch_{launch_id}.log"
    log_fh = log_path.open("w")
    proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_fh, stderr=subprocess.STDOUT)
    launches[launch_id] = {
        "id": launch_id,
        "pid": proc.pid,
        "cmd": " ".join(cmd),
        "run_name": run_name,
        "out_dir": str(out_dir),
        "log_path": str(log_path),
        "started": datetime.now().isoformat(timespec="seconds"),
        "proc": proc,
    }
    return {"launch_id": launch_id, "run_name": run_name, "pid": proc.pid}


@app.get("/api/launch/{launch_id}/log")
async def launch_log(launch_id: str) -> JSONResponse:
    info = launches.get(launch_id)
    if not info:
        raise HTTPException(404, f"unknown launch: {launch_id}")
    proc: subprocess.Popen = info["proc"]
    status = "running"
    rc = proc.poll()
    if rc is not None:
        status = "done" if rc == 0 else f"failed (rc={rc})"
    log_text = Path(info["log_path"]).read_text() if Path(info["log_path"]).is_file() else ""
    return JSONResponse({
        "launch_id": launch_id,
        "run_name": info["run_name"],
        "status": status,
        "rc": rc,
        "log_tail": "\n".join(log_text.splitlines()[-80:]),
    })


@app.get("/api/kg")
async def get_kg() -> dict:
    kg = lammps_kg.load_kg()
    return {
        "version": kg.get("_schema", {}).get("version"),
        "n_nodes": len(kg.get("nodes", [])),
        "nodes": [{"name": n["Command_Name"], "section": n.get("Section"), "description": n.get("Description", "")[:120]} for n in kg.get("nodes", [])],
    }


@app.get("/api/kg/{name:path}")
async def get_kg_node(name: str) -> dict:
    node = lammps_kg.get_node(name)
    if not node:
        raise HTTPException(404, f"unknown command: {name}")
    return node


class RecommendQuery(BaseModel):
    query: str
    k: int = 5


@app.post("/api/recommend")
async def post_recommend(q: RecommendQuery) -> dict:
    return {"query": q.query, "results": lammps_kg.recommend(q.query, k=q.k)}


@app.get("/api/launch")
async def list_launches() -> dict:
    out = []
    for lid, info in launches.items():
        proc: subprocess.Popen = info["proc"]
        rc = proc.poll()
        status = "running" if rc is None else ("done" if rc == 0 else f"failed (rc={rc})")
        out.append({
            "id": lid, "run_name": info["run_name"], "started": info["started"],
            "status": status,
        })
    return {"launches": out}


def main():
    import uvicorn
    port = 8001
    while port < 8020:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
            break
        except OSError:
            port += 1
    else:
        raise SystemExit("no available port in 8001-8019")
    print(f"LAMMPS workflow UI on http://127.0.0.1:{port}")
    uvicorn.run("lammps_server:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    main()
