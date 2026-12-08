"""Metrics for extraction quality: parse rate, schema validity, field accuracy."""

import json
import re

from .schema import JobPosting


def parse_json(text: str) -> dict | None:
    """First {...} block that parses as JSON, else None."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def validate(obj: dict) -> JobPosting | None:
    try:
        return JobPosting.model_validate(obj)
    except Exception:
        return None


def _norm_salary(s):
    if s is None:
        return None
    return re.sub(r"[^0-9a-zA-Z]", "", str(s)).lower()


def field_scores(pred: JobPosting | None, gold: dict) -> dict[str, float]:
    """Per-field 0/1 (skills: F1) of a validated prediction against gold."""
    if pred is None:
        return {f: 0.0 for f in
                ("title", "company", "location", "remote", "salary", "skills")}
    p = pred.model_dump()
    out = {
        "title": float(p["title"].strip().lower() == gold["title"].strip().lower()),
        "company": float(p["company"].strip().lower() == gold["company"].strip().lower()),
        "location": float(p["location"].strip().lower() == gold["location"].strip().lower()),
        "remote": float(p["remote"] == gold["remote"]),
        "salary": float(_norm_salary(p["salary"]) == _norm_salary(gold["salary"])),
    }
    ps = {s.lower() for s in p["skills"]}
    gs = {s.lower() for s in gold["skills"]}
    if not ps and not gs:
        out["skills"] = 1.0
    elif not ps or not gs:
        out["skills"] = 0.0
    else:
        tp = len(ps & gs)
        prec, rec = tp / len(ps), tp / len(gs)
        out["skills"] = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
    return out


def score_rows(rows: list[dict]) -> dict:
    """rows: [{'output': raw model text, 'gold': gold dict}] -> aggregate metrics."""
    n = len(rows)
    parsed = validated = 0
    totals = {f: 0.0 for f in
              ("title", "company", "location", "remote", "salary", "skills")}
    for r in rows:
        obj = parse_json(r["output"])
        if obj is None:
            continue
        parsed += 1
        pred = validate(obj)
        if pred is None:
            continue
        validated += 1
        for k, v in field_scores(pred, r["gold"]).items():
            totals[k] += v
    res = {"n": n, "json_parse_rate": round(parsed / n, 4),
           "schema_valid_rate": round(validated / n, 4)}
    for k, v in totals.items():
        res[f"acc_{k}"] = round(v / n, 4)
    res["acc_mean"] = round(sum(totals.values()) / (6 * n), 4)
    return res
