"""Parsers for LAMMPS outputs produced by the nanowire+TTM workflow.

Functions:
    parse_log(path)         -> list[pandas.DataFrame]   (one per thermo block)
    parse_ave_chunk(path)   -> (pandas.DataFrame, list[str])  long form: timestep, chunk, coord, ncount, value
    parse_te_grid(path)     -> dict with 'timestep', 'box', 'shape', 'data' (3D numpy array)
    read_atom_dump(path)    -> ase.Atoms                (via ASE, format 'lammps-dump-text')
    collect_te_grid_series(pattern)  -> dict {timestep: te_grid_dict}
"""

from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd


_STEP_HEADER_RE = re.compile(r"^\s*Step\b")
_LOOP_RE = re.compile(r"^\s*Loop time of")


def parse_log(path: str | Path) -> list[pd.DataFrame]:
    """Parse a LAMMPS log file into one DataFrame per thermo block.

    A thermo block starts with a header line beginning with 'Step' and ends at
    'Loop time of' or another header. Column names come from the header.
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    blocks: list[pd.DataFrame] = []
    headers: list[str] | None = None
    rows: list[list[float]] = []

    def flush():
        if headers and rows:
            df = pd.DataFrame(rows, columns=headers)
            blocks.append(df)

    for line in lines:
        if _STEP_HEADER_RE.match(line):
            flush()
            headers = line.split()
            rows = []
            continue
        if headers is None:
            continue
        if _LOOP_RE.match(line) or line.strip().startswith("WARNING") or line.strip().startswith("ERROR"):
            flush()
            headers = None
            rows = []
            continue
        toks = line.split()
        if len(toks) != len(headers):
            continue
        try:
            rows.append([float(t) for t in toks])
        except ValueError:
            # Hit a non-numeric line — close block.
            flush()
            headers = None
            rows = []

    flush()
    return blocks


def parse_ave_chunk(path: str | Path) -> tuple[pd.DataFrame, list[str]]:
    """Parse a 'fix ave/chunk' output file into long-form DataFrame.

    Returns (df, columns_meta) where df has columns:
        timestep, nchunks, total_count, chunk, coord1, ncount, <value_cols...>
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    # Header lines beginning with '#'; the last '#'-line lists column names per chunk.
    header_lines = [ln for ln in lines[:5] if ln.startswith("#")]
    if not header_lines:
        raise ValueError(f"No '#' header lines found in {path}")
    last_header = header_lines[-1].lstrip("# ").split()
    # Typically: 'Chunk Coord1 Ncount c_keAtom' (or more value cols)
    chunk_cols = last_header  # ['Chunk', 'Coord1', 'Ncount', 'c_keAtom', ...]

    records: list[dict] = []
    timestep = None
    nchunks = None
    total_count = None
    for ln in lines:
        ln_stripped = ln.strip()
        if not ln_stripped or ln_stripped.startswith("#") or not ln_stripped[0].isdigit() and not ln_stripped[0] == "-":
            # Skip blank/header/title (title is non-# line at the very top); also skip negative? We need first chars.
            if ln.startswith(("#", "bin ", "ITEM")):
                continue
        toks = ln.split()
        if not toks:
            continue
        # A new timestep header has exactly 3 ints: timestep, nchunks, total_count
        if len(toks) == 3:
            try:
                timestep = int(toks[0])
                nchunks = int(toks[1])
                total_count = int(toks[2])
                continue
            except ValueError:
                pass
        # Per-chunk row: same #cols as chunk_cols
        if timestep is not None and len(toks) == len(chunk_cols):
            try:
                rec = {"timestep": timestep, "nchunks": nchunks, "total_count": total_count}
                rec.update({chunk_cols[i]: float(toks[i]) for i in range(len(chunk_cols))})
                records.append(rec)
            except ValueError:
                continue

    df = pd.DataFrame.from_records(records)
    return df, chunk_cols


def parse_te_grid(path: str | Path) -> dict:
    """Parse a single 'dump grid' file produced by fix ttm/grid (or any LAMMPS grid dump).

    Returns dict with keys: 'timestep', 'box' (3x2 numpy), 'shape' (nx,ny,nz), 'field', 'data' (3D array).
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    timestep = None
    box = []
    shape = None
    field = None
    data_start = None
    for i, ln in enumerate(lines):
        if ln.startswith("ITEM: TIMESTEP"):
            timestep = int(lines[i + 1].strip())
        elif ln.startswith("ITEM: BOX BOUNDS"):
            for j in range(1, 4):
                lo, hi = map(float, lines[i + j].split()[:2])
                box.append((lo, hi))
        elif ln.startswith("ITEM: GRID SIZE"):
            shape = tuple(int(x) for x in lines[i + 1].split())
        elif ln.startswith("ITEM: GRID CELLS"):
            field = ln.split()[-1]
            data_start = i + 1
            break
    if data_start is None or shape is None:
        raise ValueError(f"Could not parse grid dump: {path}")
    nx, ny, nz = shape
    flat = np.fromstring(" ".join(lines[data_start : data_start + nx * ny * nz]), sep=" ")
    # LAMMPS writes grid cells with x fastest, then y, then z (verified for ttm/grid).
    data = flat.reshape((nz, ny, nx)).transpose(2, 1, 0)  # -> (nx, ny, nz)
    return {
        "timestep": timestep,
        "box": np.array(box),
        "shape": shape,
        "field": field,
        "data": data,
    }


def collect_te_grid_series(pattern: str | Path) -> dict[int, dict]:
    """Read all grid dumps matching a glob pattern, keyed by timestep."""
    out: dict[int, dict] = {}
    for p in sorted(glob.glob(str(pattern))):
        g = parse_te_grid(p)
        out[g["timestep"]] = g
    return out


def read_atom_dump(path: str | Path):
    """Read a per-atom custom dump using ASE."""
    from ase.io import read

    return read(str(path), format="lammps-dump-text")


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Quick smoke test of LAMMPS parsers.")
    ap.add_argument("run_dir", help="Directory containing log.*, dump-*, Te_grid_*, ke_perfil_*.dat")
    args = ap.parse_args()
    rd = Path(args.run_dir)

    summary: dict = {}
    for log in sorted(rd.glob("log.*")):
        blocks = parse_log(log)
        summary[log.name] = {"blocks": len(blocks), "rows_per_block": [len(b) for b in blocks], "columns_first_block": list(blocks[0].columns) if blocks else []}
    for kep in sorted(rd.glob("ke_perfil_*.dat")):
        df, cols = parse_ave_chunk(kep)
        summary[kep.name] = {"rows": len(df), "timesteps": sorted(df["timestep"].unique().tolist())[:5] + (["..."] if df["timestep"].nunique() > 5 else []), "columns": cols}
    te_pattern = rd / "Te_grid_*.dump"
    te_files = sorted(glob.glob(str(te_pattern)))
    if te_files:
        first = parse_te_grid(te_files[0])
        summary["Te_grid_series"] = {"n_files": len(te_files), "first_timestep": first["timestep"], "shape": first["shape"], "field": first["field"], "data_min": float(first["data"].min()), "data_max": float(first["data"].max())}
    print(json.dumps(summary, indent=2, default=str))
