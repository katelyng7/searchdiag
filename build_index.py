"""Build the search index. Run once with `make setup` (or `python build_index.py`).

1. Download PMC-Patients (CC BY-NC-SA 4.0) from Hugging Face.
2. Take a seeded random sample of 10,000 patients as the index and embed them.
3. Hold out 20 evaluation patients from articles that are NOT in the index.

Outputs: data/cases.jsonl, data/emb.npy, eval/queries.jsonl
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

SEED = 0
INDEX_SIZE = 10_000
EVAL_SIZE = 20
MIN_QUERY_CHARS = 500  # an eval story needs this much text before its diagnosis is first named
MAX_QUERY_CHARS = 3000  # longer than this and the text has usually given the answer away in other words
MIN_INDEX_ARTICLES = 2  # an eval diagnosis needs this many other articles in the index
EMBEDDER = "BAAI/bge-small-en-v1.5"
# Titles like "lymphoma mimicking sarcoidosis" name a diagnosis the patient does not have.
MISLEADING_TITLE = re.compile(r"mimick|masquerad|misdiagnos|resembl|simulat|differential", re.I)


def load_patients():
    path = hf_hub_download("zhengyun21/PMC-Patients", "PMC-Patients.csv", repo_type="dataset")
    csv.field_size_limit(sys.maxsize)
    patients = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pmcid = Path(row["file_path"]).stem  # "oa_comm/PMC000xxxxxx/PMC497050.xml" -> "PMC497050"
            patients.append({
                "uid": row["patient_uid"],
                "pmcid": pmcid,
                "pmid": row["PMID"],
                # The CSV stores a line break as the two characters "\" and "n". Left alone, they show up
                # in the page and glue an "n" onto the first word of each paragraph for keyword search.
                "title": row["title"].replace("\\n", " "),
                "text": row["patient"].replace("\\n", "\n"),
                "url": f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
            })
    return patients


def patterns(d):
    """Three regexes that find a diagnosis by name, from loosest to strictest use:

    leak:  synonyms plus abbreviations. Cuts the story before the diagnosis is first named, so it
           errs towards matching. Abbreviations must match exactly ("TB", not "tb").
    name:  synonyms only, as case-insensitive word prefixes ("sarcoid" finds "Sarcoidosis"). Scores a
           list of diagnosis names. Abbreviations are left out because "GBS" is also a bacterium.
    title: strict phrases, when the diagnosis has them. Labels an article by its title, where
           "celiac" alone would wrongly match "celiac artery compression".
    """
    def any_of(words):
        return "|".join(rf"(?i:\b{re.escape(w)})" for w in words)

    abbreviations = "".join(rf"|\b{re.escape(a)}\b" for a in d["abbreviations"])
    return {
        "leak": re.compile(any_of(d["synonyms"]) + abbreviations),
        "name": re.compile(any_of(d["synonyms"])),
        "title": re.compile(any_of(d.get("title_phrases") or d["synonyms"])),
    }


def pick_eval(patients, index, rng):
    """One held-out patient per diagnosis. The label comes from the article title. The query is the
    patient text cut by code just before the diagnosis is first named."""
    pool = json.loads(Path("eval/diagnoses.json").read_text())
    for d in pool:
        d["patterns"] = patterns(d)
    rng.shuffle(pool)
    index_pmids = {c["pmid"] for c in index}

    def label(p):  # the single pool diagnosis this title names, or None
        if MISLEADING_TITLE.search(p["title"]):
            return None
        named = [d for d in pool if d["patterns"]["title"].search(p["title"])]
        return named[0]["diagnosis"] if len(named) == 1 else None

    index_articles = {}  # diagnosis -> articles in the index whose title names it
    for c in index:
        index_articles.setdefault(label(c), set()).add(c["pmid"])
    outside = {}  # diagnosis -> labeled patients from articles outside the index
    for p in patients:
        if p["pmid"] not in index_pmids:
            outside.setdefault(label(p), []).append(p)

    queries = []
    for d in pool:
        if len(queries) == EVAL_SIZE:
            break
        if len(index_articles.get(d["diagnosis"], ())) < MIN_INDEX_ARTICLES:
            continue
        options = []
        for p in outside.get(d["diagnosis"], []):
            first = d["patterns"]["leak"].search(p["text"])
            if not first:
                continue
            story = p["text"][: first.start()]
            story = story[: story.rfind(". ") + 1]  # drop the half sentence that leads up to the name
            if MIN_QUERY_CHARS <= len(story) <= MAX_QUERY_CHARS:
                options.append((p, story))
        if not options:
            continue
        p, story = rng.choice(options)
        assert not d["patterns"]["leak"].search(story), "leak: the query names its own diagnosis"
        queries.append({
            "uid": p["uid"], "pmcid": p["pmcid"], "title": p["title"], "diagnosis": d["diagnosis"],
            "synonyms": d["synonyms"], "abbreviations": d["abbreviations"],
            "title_phrases": d.get("title_phrases"), "query": story,
        })
    return queries


def main():
    rng = random.Random(SEED)
    patients = load_patients()
    print(f"loaded {len(patients)} patients")

    index = rng.sample(patients, INDEX_SIZE)
    queries = pick_eval(patients, index, rng)
    print(f"held out {len(queries)} eval patients: {[q['diagnosis'] for q in queries]}")

    Path("data").mkdir(exist_ok=True)
    with open("data/cases.jsonl", "w") as f:
        for c in index:
            f.write(json.dumps(c) + "\n")
    with open("eval/queries.jsonl", "w") as f:
        for q in queries:
            f.write(json.dumps(q) + "\n")

    model = SentenceTransformer(EMBEDDER)  # uses a GPU (cuda or mps) when one is available
    print(f"embedding {len(index)} cases on {model.device}")
    texts = [c["title"] + "\n" + c["text"] for c in index]  # cut at 512 tokens by the model
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
    np.save("data/emb.npy", emb.astype(np.float32))
    print(f"saved data/cases.jsonl, data/emb.npy {emb.shape}, eval/queries.jsonl")


if __name__ == "__main__":
    main()
