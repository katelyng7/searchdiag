"""Retrieval-only evaluation for Part B. No LLM anywhere in this file.

Each test query is ranked against every index document. A query scores a hit at k when a case with
the same diagnosis, always from a different article, is in its top k. Systems: BM25, the base
embedder, and any fine-tuned checkpoints named on the command line.

    python ft_eval.py                    # baseline: BM25 and the base embedder
    python ft_eval.py models/ft-3000     # adds the fine-tuned model, with bootstrap intervals
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

import bm25s
import numpy as np
from sentence_transformers import SentenceTransformer

from build_index import EMBEDDER

DATA, RESULTS = Path("data/ft"), Path("eval/results")
CONDITIONS = ["clean", "noisy"]
SETS = ["seen", "unseen"]
METRICS = ["hit@1", "hit@5", "hit@10", "mrr"]
BOOTSTRAP, SEED = 10_000, 0


def load(name):
    return [json.loads(line) for line in open(DATA / f"{name}.jsonl")]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]


def doc_embeddings(model, tag, docs):
    """Embed every index document once and keep the result. The file name carries a hash of the
    documents (and of the model weights, inside the tag), so a stale file is never reused."""
    cache = DATA / f"emb_{tag}_{file_hash(DATA / 'docs.jsonl')}.npy"
    if not cache.exists():
        np.save(cache, model.encode([d["text"] for d in docs], batch_size=64, normalize_embeddings=True, show_progress_bar=True))
    return np.load(cache)


def dense_scores(model_name, tag, docs, texts):
    model = SentenceTransformer(model_name)
    queries = model.encode(texts, batch_size=64, normalize_embeddings=True)
    return queries @ doc_embeddings(model, tag, docs).T  # unit vectors, so this is cosine similarity


def bm25_scores(docs, texts):
    bm25 = bm25s.BM25()
    bm25.index(bm25s.tokenize([d["text"] for d in docs], stopwords="en", show_progress=False), show_progress=False)
    tokens = bm25s.tokenize(texts, stopwords="en", return_ids=False, show_progress=False)
    return np.stack([bm25.get_scores(t) for t in tokens])


def first_hit_ranks(scores, relevant):
    """For each query, the rank of its best same-diagnosis document. 1 is the top.
    0 means no same-diagnosis document scored above zero, which BM25 can do when no word is shared."""
    best = np.where(relevant, scores, -np.inf).max(axis=1)
    ranks = 1 + (scores > best[:, None]).sum(axis=1)
    return np.where(best > 0, ranks, 0)


def per_query(ranks, metric):
    """One number per query: 1 or 0 for hit@k, and 1/rank for mrr."""
    found = ranks > 0
    if metric == "mrr":
        return np.where(found, 1 / np.maximum(ranks, 1), 0.0)
    return (found & (ranks <= int(metric.split("@")[1]))).astype(float)


def paired_bootstrap(a, b, rng):
    """Mean of b - a over the same queries, with a 95% interval from resampling the queries."""
    diff = b - a
    means = diff[rng.integers(0, len(diff), (BOOTSTRAP, len(diff)))].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def table(result):
    lines = ["| Test set | Queries | Condition | System | hit@1 | hit@5 | hit@10 | MRR |", "|---|---|---|---|---|---|---|---|"]
    for r in result["rows"]:
        lines.append(f"| {r['set']} diagnoses | {r['n']} | {r['condition']} | {r['system']} | "
                     + " | ".join(f"{r[m]:.3f}" for m in METRICS) + " |")
    if result["bootstrap"]:
        lines += ["", "Difference, with a paired bootstrap 95% interval. An interval that includes 0 is not a clear difference.", "",
                  "| Test set | Condition | Comparison | hit@1 | hit@5 | hit@10 | MRR |", "|---|---|---|---|---|---|---|"]
        cell = {(b["set"], b["condition"], b["system"], b["versus"], b["metric"]): b for b in result["bootstrap"]}
        for s, c, name, other in dict.fromkeys((b["set"], b["condition"], b["system"], b["versus"]) for b in result["bootstrap"]):
            cells = [cell[s, c, name, other, m] for m in METRICS]
            lines.append(f"| {s} diagnoses | {c} | {name} minus {other} | "
                         + " | ".join(f"{b['difference']:+.3f} ({b['low']:+.3f} to {b['high']:+.3f})" for b in cells) + " |")
    return "\n".join(lines) + "\n"


def main(checkpoints):
    docs, test = load("docs"), load("test")
    queries = [(q, c) for c in CONDITIONS for q in test]
    texts = [q[c] for q, c in queries]
    relevant = np.array([q["dx"] for q, _ in queries])[:, None] == np.array([d["dx"] for d in docs])[None, :]
    assert relevant.any(axis=1).all(), "a test query has no same-diagnosis case in the index"

    ranks = {"bm25": first_hit_ranks(bm25_scores(docs, texts), relevant),
             "base": first_hit_ranks(dense_scores(EMBEDDER, "base", docs, texts), relevant)}
    trained = {}
    for path in checkpoints:
        name = Path(path).name
        trained[name] = json.load(open(Path(path) / "run.json"))
        tag = f"{name}-{file_hash(next(Path(path).rglob('*.safetensors')))}"
        ranks[name] = first_hit_ranks(dense_scores(path, tag, docs, texts), relevant)

    rows, bootstrap, rng = [], [], np.random.default_rng(SEED)
    for s in SETS:
        for c in CONDITIONS:
            pick = np.array([q["set"] == s and cond == c for q, cond in queries])
            for name in ranks:
                rows.append({"set": s, "condition": c, "system": name, "n": int(pick.sum()),
                             **{m: float(per_query(ranks[name][pick], m).mean()) for m in METRICS}})
            for name in trained:
                for other in ("base", "bm25"):
                    for m in METRICS:
                        diff, low, high = paired_bootstrap(per_query(ranks[other][pick], m), per_query(ranks[name][pick], m), rng)
                        bootstrap.append({"set": s, "condition": c, "system": name, "versus": other, "metric": m,
                                          "difference": diff, "low": low, "high": high})

    result = {
        "date": datetime.date.today().isoformat(), "what": "retrieval only, no LLM", "base_embedder": EMBEDDER,
        "data": json.load(open(DATA / "stats.json")), "docs_hash": file_hash(DATA / "docs.jsonl"),
        "trained": trained, "rows": rows, "bootstrap": bootstrap,
        "bootstrap_resamples": BOOTSTRAP, "seed": SEED,
        "queries": [{"uid": q["uid"], "set": q["set"], "condition": c} for q, c in queries],
        "ranks": {name: r.tolist() for name, r in ranks.items()},  # rank of the first same-diagnosis case, 0 = none
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    stem = RESULTS / f"{result['date']}-retrieval-{'final' if checkpoints else 'baseline'}"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=1))
    stem.with_suffix(".md").write_text(table(result))
    print(table(result))
    print(f"saved {stem}.json and {stem}.md")


if __name__ == "__main__":
    main(sys.argv[1:])
