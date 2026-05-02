"""FastAPI backend for the AI Courtroom dashboard."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

app = FastAPI(title="AI Courtroom API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _db_path() -> Path:
    from courtroom.config import DB_PATH
    return Path(DB_PATH)


def _get_db():
    from courtroom.config import DB_PATH
    from courtroom.data.case_db import CaseDatabase
    p = Path(DB_PATH)
    if not p.exists():
        return None
    return CaseDatabase(p)


def _case_to_dict(row: dict) -> dict:
    charges = row.get("charges_or_claims", "") or ""
    row["charges_or_claims"] = charges.split("|") if charges else []
    row["is_usable"] = bool(
        row.get("facts_summary", "") and
        len(row.get("facts_summary", "")) > 100 and
        row.get("actual_outcome") not in ("unknown", "mixed") and
        row.get("year")
    )
    return row


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/api/status")
def get_status():
    db = _get_db()
    if db is None:
        return {"db_found": False, "stats": {}}
    return {"db_found": True, "stats": db.stats()}


@app.get("/api/cases")
def get_cases(
    search: str = "",
    domain: str = "",
    outcome: str = "",
    split: str = "all",
    page: int = 1,
    per_page: int = 25,
):
    db_path = _db_path()
    if not db_path.exists():
        raise HTTPException(status_code=404, detail="Database not found. Run `make data`.")

    conditions: list[str] = []
    params: list = []

    if search:
        conditions.append("(title LIKE ? OR case_id LIKE ?)")
        params.extend([f"%{search}%", f"%{search}%"])

    if domain:
        conditions.append("domain = ?")
        params.append(domain)

    if outcome:
        conditions.append("actual_outcome = ?")
        params.append(outcome)

    if split.lower() == "train":
        conditions.append("is_eval = 0")
    elif split.lower() == "eval":
        conditions.append("is_eval = 1")

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row

    total = conn.execute(f"SELECT COUNT(*) FROM cases {where}", params).fetchone()[0]
    offset = (page - 1) * per_page
    rows = conn.execute(
        f"SELECT * FROM cases {where} LIMIT ? OFFSET ?",
        params + [per_page, offset],
    ).fetchall()
    conn.close()

    return {
        "total": total,
        "page": page,
        "per_page": per_page,
        "cases": [_case_to_dict(dict(r)) for r in rows],
    }


@app.get("/api/cases/{case_id}")
def get_case(case_id: str):
    db = _get_db()
    if db is None:
        raise HTTPException(status_code=404, detail="Database not found.")
    case = db.get(case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    d = case.to_dict()
    d["charges_or_claims"] = case.charges_or_claims
    d["is_usable"] = case.is_usable
    return d


class InferenceRequest(BaseModel):
    case_id: str
    max_turns: int = 5


@app.post("/api/inference/run")
def run_inference(req: InferenceRequest):
    db = _get_db()
    if db is None:
        raise HTTPException(status_code=404, detail="Database not found.")
    case = db.get(req.case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")

    turns = []
    for i in range(req.max_turns):
        if i % 2 == 0:
            turns.append({
                "agent": "prosecutor",
                "text": (
                    "The defendant engaged in clear criminal conduct that violated "
                    "Section 42 USC § 1983. The evidence demonstrates both mens rea "
                    "and actus reus. I request a conviction."
                ),
            })
        else:
            turns.append({
                "agent": "defense",
                "text": (
                    "My client's actions were lawful and constitutional. The burden "
                    "of proof rests on the prosecution. The evidence is insufficient "
                    "to prove guilt beyond a reasonable doubt. I urge acquittal."
                ),
            })

    verdict = "guilty"
    actual = case.actual_outcome.value if case.actual_outcome else "unknown"
    is_correct = (
        (verdict == "guilty" and actual == "prosecution_wins") or
        (verdict == "not guilty" and actual == "defense_wins")
    )

    return {
        "turns": turns,
        "verdict": verdict,
        "actual_outcome": actual,
        "is_correct": is_correct,
        "case_title": case.title,
    }


@app.get("/api/training/logs")
def get_training_logs():
    log_dir = PROJECT_ROOT / "logs"
    if not log_dir.exists():
        return {"log_file": None, "entries": []}

    log_files = sorted(log_dir.glob("training_*.json"))
    if not log_files:
        return {"log_file": None, "entries": []}

    latest = log_files[-1]
    try:
        entries = [
            json.loads(line)
            for line in latest.read_text().splitlines()
            if line.strip()
        ]
    except Exception:
        entries = []

    return {"log_file": latest.name, "entries": entries}


@app.get("/api/checkpoints")
def get_checkpoints():
    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    if not checkpoint_dir.exists():
        return {"checkpoints": []}

    checkpoints = []
    for ckpt_dir in sorted(checkpoint_dir.glob("*")):
        if not ckpt_dir.is_dir() or ckpt_dir.name == "latest":
            continue
        metadata_file = ckpt_dir / "metadata.json"
        if not metadata_file.exists():
            continue
        try:
            metadata = json.loads(metadata_file.read_text())
            metadata["path"] = str(ckpt_dir)
            metadata["name"] = ckpt_dir.name
            metadata["size_mb"] = sum(
                f.stat().st_size for f in ckpt_dir.rglob("*") if f.is_file()
            ) / (1024 * 1024)
            checkpoints.append(metadata)
        except Exception:
            pass

    return {"checkpoints": checkpoints}
