"""Knowledge Graph for LAMMPS commands used by the nanowire+TTM workflow.

Loads eng/assets/lammps_kg_v1.json and exposes:
    load_kg()              -> dict (full KG with _schema + nodes)
    list_commands()        -> list[str] of command names
    get_node(name)         -> dict
    recommend(query, k=5)  -> list[(score, node)] ranked by keyword overlap

The recommender is intentionally simple (no LLM, no embeddings): it scores nodes
by counting unique query keywords that appear in description, section, options,
usage conditions, and the 'conditions' / 'connections' lists. Good enough for
the v1 specific-case workflow. Plug a real LLM later via OpenRouter (.env).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
KG_PATH = REPO_ROOT / "eng" / "assets" / "lammps_kg_v1.json"

_STOPWORDS = {
    "a","al","ante","bajo","con","de","del","desde","el","en","entre","es","la","las","lo","los",
    "para","por","que","se","si","sin","sobre","una","unas","uno","unos","y","o","u","tras","como",
    "the","a","an","and","or","for","of","to","in","with","on","by","is","are","was","were",
}

def _tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-záéíóúñ_/0-9]+", (text or "").lower()) if t and t not in _STOPWORDS and len(t) > 1]


@lru_cache(maxsize=1)
def load_kg() -> dict:
    return json.loads(KG_PATH.read_text())


def list_commands() -> list[str]:
    return [n["Command_Name"] for n in load_kg()["nodes"]]


def get_node(name: str) -> dict | None:
    for n in load_kg()["nodes"]:
        if n["Command_Name"] == name:
            return n
    return None


def _node_haystack(node: dict) -> str:
    parts: list[str] = [
        node.get("Command_Name", ""),
        node.get("Section", ""),
        node.get("Description", ""),
        node.get("Usage_Conditions", "") or "",
        node.get("Final_comments", "") or "",
        " ".join(node.get("Options", []) or []),
        " ".join(node.get("conditions", []) or []),
        " ".join(node.get("connections", []) or []),
        " ".join(node.get("Relationships", []) or []),
    ]
    return " ".join(parts).lower()


def recommend(query: str, k: int = 5) -> list[dict]:
    """Return top-k nodes ranked by keyword overlap with the query.

    Result entries: {'command', 'section', 'score', 'matched_terms', 'why'}.
    'why' surfaces the 'conditions' that matched, so the recommender is auditable.
    """
    tokens = set(_tokenize(query))
    if not tokens:
        return []
    scored: list[tuple[float, list[str], dict]] = []
    for node in load_kg()["nodes"]:
        hay = _node_haystack(node)
        matched = sorted(t for t in tokens if t in hay)
        if not matched:
            continue
        # Weight: condition matches count 2x, name match 3x, plain text 1x.
        score = 0.0
        name = (node.get("Command_Name", "") or "").lower()
        conds = " ".join(node.get("conditions", []) or []).lower()
        for t in matched:
            if t in name:
                score += 3.0
            elif t in conds:
                score += 2.0
            else:
                score += 1.0
        scored.append((score, matched, node))
    scored.sort(key=lambda x: (-x[0], x[2]["Command_Name"]))
    out = []
    for score, matched, node in scored[:k]:
        out.append({
            "command": node["Command_Name"],
            "section": node.get("Section"),
            "score": round(score, 2),
            "matched_terms": matched,
            "description": node.get("Description"),
            "final_comments": node.get("Final_comments"),
            "options": node.get("Options"),
            "connections": node.get("connections"),
        })
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Query the LAMMPS KG.")
    ap.add_argument("query", nargs="*", help="Natural-language query; if omitted, list all commands.")
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()
    if not args.query:
        for c in list_commands():
            print(c)
    else:
        q = " ".join(args.query)
        for r in recommend(q, k=args.k):
            print(f"[{r['score']:>4}] {r['command']:<22}  ({r['section']})  matched={r['matched_terms']}")
