"""Fine-tune the base embedder on same-diagnosis pairs. Part B, step 6.

    python ft_train.py 300      # smoke test
    python ft_train.py 3000

Each training row is (query, positive, hard negative):
  query          a training case's presentation, clean or noisy
  positive       a case with the same diagnosis from a different article
  hard negative  a case the base embedder puts in the query's top 50 that has a different diagnosis
                 and is not above or below the true one in MONDO
Test articles and unseen diagnoses are not in data/ft/train.jsonl, and negatives are drawn only from
training cases, so neither can reach the model. Run the baseline eval first: it saves the base
embeddings of the index that the hard negatives are mined from.
"""
import datetime
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import sentence_transformers
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.util import batch_to_device
from transformers import get_linear_schedule_with_warmup

from build_index import EMBEDDER
from ft_data import ancestors_of, related
from ft_eval import DATA, doc_embeddings, file_hash, load

CONFIG = {"base": EMBEDDER, "n_cases": 3000, "epochs": 2, "batch_size": 16, "lr": 2e-5, "warmup_share": 0.1,
          "hard_negative_pool": 50, "loss": "MultipleNegativesRankingLoss", "max_grad_norm": 1.0, "seed": 0,
          # Sized for a 24 GB laptop: 16 rows of 3 texts, each cut to its first 256 tokens. A batch of 32
          # at 512 tokens ran out of memory (30 GB), and 32 at 256 pushed the machine into swap.
          # Evaluation still reads 512 tokens, for every model.
          "train_max_tokens": 256}


def rows_with_negatives(model, docs, prepared, pool, rng):
    """Add the positive's text and a mined hard negative to each prepared training query."""
    position = {d["uid"]: i for i, d in enumerate(docs)}
    ancestors = ancestors_of(json.load(open("data/diseases.json")))
    queries = [r[r["variant"]] for r in prepared]
    scores = model.encode(queries, batch_size=64, normalize_embeddings=True) @ doc_embeddings(model, "base", docs).T
    scores[:, [d["part"] != "train" for d in docs]] = -np.inf  # a case of an unseen diagnosis is never a negative
    rows = []
    for r, query, s in zip(prepared, queries, scores):
        nearest = np.argsort(-s)[:pool].tolist()
        allowed = [i for i in nearest if not related(docs[i]["dx"], r["dx"], ancestors)]
        if allowed:
            negative = docs[rng.choice(allowed)]
            rows.append({"dx": r["dx"], "negative_dx": negative["dx"], "query": query,
                         "positive": docs[position[r["positive"]]]["text"], "negative": negative["text"]})
    return rows


def batches(rows, size, rng):
    """Shuffle the rows into batches in which no diagnosis appears twice. Inside a batch, every other
    row's positive and negative count as wrong answers, so a second row with the same diagnosis, or a
    hard negative that shares another row's diagnosis, would teach the model something false."""
    rows = rows[:]
    rng.shuffle(rows)
    filling, full = [], []
    for row in rows:
        home = next((b for b in filling if row["dx"] not in b["taken"] and row["negative_dx"] not in b["queries"]), None)
        if home is None:
            home = {"rows": [], "queries": set(), "taken": set()}
            filling.append(home)
        home["rows"].append(row)
        home["queries"].add(row["dx"])
        home["taken"] |= {row["dx"], row["negative_dx"]}
        if len(home["rows"]) == size:
            filling.remove(home)
            full.append(home["rows"])
    return full + [b["rows"] for b in filling if len(b["rows"]) > 1]


def train(n_cases):
    config = {**CONFIG, "n_cases": n_cases}
    rng = random.Random(config["seed"])
    torch.manual_seed(config["seed"])
    docs, prepared = load("docs"), load("train")[:n_cases]
    model = SentenceTransformer(config["base"])
    rows = rows_with_negatives(model, docs, prepared, config["hard_negative_pool"], rng)
    data_hash = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    plan = [b for _ in range(config["epochs"]) for b in batches(rows, config["batch_size"], rng)]
    print(f"{len(rows)} rows, {len(plan)} steps on {model.device}, data hash {data_hash[:12]}")

    full_length, model.max_seq_length = model.max_seq_length, config["train_max_tokens"]
    loss_fn = MultipleNegativesRankingLoss(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    schedule = get_linear_schedule_with_warmup(optimizer, round(config["warmup_share"] * len(plan)), len(plan))
    model.train()
    losses, start = [], time.time()
    for step, batch in enumerate(plan, start=1):
        columns = [[r[key] for r in batch] for key in ("query", "positive", "negative")]
        features = [batch_to_device(model.preprocess(texts), model.device) for texts in columns]
        loss = loss_fn(features, None)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        losses.append(loss.item())
        if model.device.type == "mps":
            torch.mps.empty_cache()  # batches differ in length, and without this the GPU cache only grows
        if step % 10 == 0 or step == len(plan):
            gpu = f"  gpu {torch.mps.driver_allocated_memory() / 2**30:.1f} GB" if model.device.type == "mps" else ""
            print(f"step {step}/{len(plan)}  loss {np.mean(losses[-10:]):.3f}  {time.time() - start:.0f}s{gpu}", flush=True)
    model.eval()
    model.max_seq_length = full_length  # the saved model reads 512 tokens again, like the base model

    out = Path("models") / f"ft-{n_cases}"
    model.save(str(out))
    json.dump({
        "config": config, "seed": config["seed"], "data_hash": data_hash, "docs_hash": file_hash(DATA / "docs.jsonl"),
        "rows": len(rows), "steps": len(plan), "diagnoses_in_training": len({r["dx"] for r in rows}),
        "loss_first_10_steps": float(np.mean(losses[:10])), "loss_last_10_steps": float(np.mean(losses[-10:])),
        "seconds": round(time.time() - start), "device": str(model.device), "date": datetime.date.today().isoformat(),
        "versions": {"sentence_transformers": sentence_transformers.__version__, "torch": torch.__version__},
    }, open(out / "run.json", "w"), indent=1)
    print(f"saved {out}")


if __name__ == "__main__":
    train(int(sys.argv[1]) if len(sys.argv) > 1 else CONFIG["n_cases"])
