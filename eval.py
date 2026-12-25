"""Mini-eval: a smoke test on 20 held-out patients whose diagnosis was cut out of the text by code.

Run with `make eval`. Saves eval/results/<date>.json. Every number in the README comes from that file.

Scoring: a list of diagnosis names is a hit when any of its first 5 names contains one of the true
diagnosis's synonyms. Abbreviations do not count, because "GBS" is also a bacterium.
"""
import json
import time
from datetime import date
from pathlib import Path

import openai

import llm
import retrieval
from app import CASES, MODEL_VERSION, search
from build_index import patterns

TOP = 5


def hit(names, pattern):
    return any(pattern.search(name) for name in names[:TOP])


def case_hit(positions, pattern):
    """Case-level check for retrieval alone: does a top-10 case have the diagnosis in its title?"""
    return any(pattern.search(CASES[i]["title"]) for i in positions[:10])


def search_with_retry(story, trace):
    for attempt in range(8):  # the account allows a limited number of tokens per minute
        try:
            return search(story, trace)
        except openai.RateLimitError:
            time.sleep(30)
    raise SystemExit("rate limit: gave up after 8 tries")


def main():
    if not llm.LIVE:
        raise SystemExit("Set OPENAI_API_KEY first. The eval never runs on mocked answers.")
    queries = [json.loads(line) for line in open("eval/queries.jsonl")]
    rows = []
    for n, q in enumerate(queries, start=1):
        pattern, in_title = patterns(q)["name"], patterns(q)["title"]
        story = q["query"]
        dense = retrieval.dense(story, 50)
        bm25 = retrieval.keyword(story, 50)
        trace = {}
        out = search_with_retry(story, trace)
        shown = out["candidates"]
        right = next((c for c in shown[:TOP] if pattern.search(c["diagnosis"])), None)
        rows.append({
            "uid": q["uid"],
            "diagnosis": q["diagnosis"],
            "status": out["status"],
            "llm_alone_top5": trace.get("proposed", [])[:TOP],
            "full_system_top5": [c["diagnosis"] for c in shown[:TOP]],
            "llm_alone_hit": hit(trace.get("proposed", []), pattern),
            "full_system_hit": right is not None,
            "right_found_by": right["found_by"] if right else [],
            "right_evidence": right["evidence"] if right else "",
            "dense_case_hit10": case_hit(dense, in_title),
            "bm25_case_hit10": case_hit(bm25, in_title),
            "fused_case_hit10": case_hit(retrieval.fuse([dense, bm25]), in_title),
            "candidates_shown": len(shown),
            "candidates_supported": sum(c["evidence"] == "supported" for c in shown),
            "quotes_checked": trace.get("quotes_checked", 0),
            "quotes_removed": trace.get("quotes_removed", 0),
        })
        print(f"{n:2}/{len(queries)} {q['diagnosis'][:34]:34} llm_alone={rows[-1]['llm_alone_hit']!s:5} "
              f"full={rows[-1]['full_system_hit']!s:5} evidence={rows[-1]['right_evidence'] or '-'}", flush=True)

    total = len(rows)
    count = lambda key: sum(bool(r[key]) for r in rows)
    checked, removed = sum(r["quotes_checked"] for r in rows), sum(r["quotes_removed"] for r in rows)
    shown, supported = sum(r["candidates_shown"] for r in rows), sum(r["candidates_supported"] for r in rows)
    hits = [r for r in rows if r["full_system_hit"]]
    summary = {
        "queries": total,
        "diagnosis_recall_at_5_llm_alone": count("llm_alone_hit") / total,
        "diagnosis_recall_at_5_full_system": count("full_system_hit") / total,
        "right_diagnosis_shown_with_a_supporting_case": sum(r["right_evidence"] == "supported" for r in rows) / total,
        "citation_validity_before_validator": (checked - removed) / checked if checked else None,
        "quotes_checked": checked,
        "quotes_removed_by_validator": removed,
        "evidence_rate": supported / shown if shown else None,
        "route_contribution_of_right_diagnoses": {
            "similar_patients_only": sum(r["right_found_by"] == ["similar_patients"] for r in hits),
            "proposed_only": sum(r["right_found_by"] == ["proposed"] for r in hits),
            "both": sum(len(r["right_found_by"]) == 2 for r in hits),
        },
        "retrieval_only_case_hit_at_10": {
            "dense_raw_story": count("dense_case_hit10") / total,
            "bm25_raw_story": count("bm25_case_hit10") / total,
            "fused_raw_story": count("fused_case_hit10") / total,
        },
    }
    result = {"date": date.today().isoformat(), "model_version": MODEL_VERSION, "summary": summary, "rows": rows}
    Path("eval/results").mkdir(exist_ok=True)
    path = Path(f"eval/results/{result['date']}.json")
    path.write_text(json.dumps(result, indent=1))
    path.with_suffix(".md").write_text(table(summary))  # the README table is this file, copied
    print(json.dumps(summary, indent=1))
    print("saved", path)


def table(s):
    """The results as a markdown table, so the README never holds a hand-typed number."""
    n = s["queries"]
    share = lambda x: "n/a" if x is None else f"{round(x * n)}/{n}"
    route = s["route_contribution_of_right_diagnoses"]
    hit10 = s["retrieval_only_case_hit_at_10"]
    validity = s["citation_validity_before_validator"]
    rows = [
        ("Diagnosis recall@5, LLM alone (no retrieval)", share(s["diagnosis_recall_at_5_llm_alone"])),
        ("Diagnosis recall@5, full system", share(s["diagnosis_recall_at_5_full_system"])),
        ("Right diagnosis shown with a supporting published case", share(s["right_diagnosis_shown_with_a_supporting_case"])),
        ("Evidence rate (candidates shown that have a supporting case)", "n/a" if s["evidence_rate"] is None else f"{s['evidence_rate']:.0%}"),
        ("Citation validity before the validator (quotes that were exact)",
         "n/a" if validity is None else f"{validity:.0%} ({s['quotes_checked'] - s['quotes_removed_by_validator']}/{s['quotes_checked']})"),
        ("Citation validity after the validator", "100% by construction"),
        ("Right diagnosis found by: similar patients only / proposed only / both",
         f"{route['similar_patients_only']} / {route['proposed_only']} / {route['both']}"),
        ("Retrieval alone, case-level hit@10: dense / BM25 / fused, raw story",
         f"{share(hit10['dense_raw_story'])} / {share(hit10['bm25_raw_story'])} / {share(hit10['fused_raw_story'])}"),
    ]
    return "| Metric | Result |\n|---|---|\n" + "\n".join(f"| {name} | {value} |" for name, value in rows) + "\n"


if __name__ == "__main__":
    main()
