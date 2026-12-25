"""Part B data, made by code with no LLM: label each case from its article title, remove the answer
from its text, split by article, and add noise to the queries. Writes data/ft/*.jsonl.

Needs data/diseases.json (from mondo.py). Run with `make ft-data`.
"""
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from build_index import MISLEADING_TITLE, load_patients

SEED = 0
MIN_ARTICLES = 3         # keep a diagnosis only if this many different articles are labeled with it
MAX_DESCENDANTS = 20     # a MONDO term with more sub-diseases than this is an umbrella, not a diagnosis
MIN_NAME_CHARS = 4       # shorter names ("flu") match too much
# One-word MONDO names that say what happened but not where ("abscess"), or that are plainly wrong
# ("pituitary" is listed as a synonym of hypophysitis). Found by reading the 150 most common labels,
# before any model was run. A title matched only by one of these gets no label.
NOT_A_DIAGNOSIS = {"thrombosis", "thromboses", "thrombus", "abscess", "ulcer", "ulcers", "hyperplasia", "hyperplastic",
                   "calcification", "calcinosis", "macrocalcification", "pituitary", "hypophysis", "calculus"}
RARE_WORD_SHARE = 0.01   # a name's word found in under 1% of cases gives the disease away by itself
MIN_CHARS = 300          # a presentation shorter than this says too little
MAX_QUERY_CHARS = 3000   # queries are kept short enough to read
UNSEEN_SHARE = 0.15      # this share of diagnoses never appears in training
N_SEEN, N_UNSEEN = 100, 50
MAX_TRAIN = 3000         # training queries prepared; ft_train.py uses the first N_CASES of them
MAX_DISTRACTORS, DROP_SHARE = 6, 0.15
OUT = Path("data/ft")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")  # not a bare line break: some texts break lines mid-sentence


def words(text):
    """Lower-case words without accents or possessives: "Behçet's Disease" -> ["behcet", "disease"]."""
    text = re.sub(r"['’]s\b", "", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", text)


class _Flat(dict):
    def __missing__(self, code):
        ch = unicodedata.normalize("NFKD", chr(code))[0].lower()
        self[code] = ch if len(ch) == 1 else chr(code)
        return self[code]


_flat = _Flat()


def flat(text):
    """The text lower-cased and without accents, character for character, so its length is unchanged."""
    return text.translate(_flat)


def sentences(text):
    return [" ".join(s.split()) for s in SENTENCE_END.split(text) if s.strip()]


# ---------- the disease dictionary ----------

def ancestors_of(diseases):
    """For each disease id, the set of every id above it in MONDO."""
    memo = {}

    def up(tid):
        if tid not in memo:
            memo[tid] = set()  # stops a loop if the ontology ever has a cycle
            found = set()
            for parent in diseases[tid]["parents"]:
                found |= {parent} | up(parent)
            memo[tid] = found
        return memo[tid]

    return {tid: up(tid) for tid in diseases}


def related(a, b, ancestors):
    """True when two diagnoses are the same or one sits above the other in MONDO."""
    return a == b or a in ancestors[b] or b in ancestors[a]


def title_names(diseases, ancestors):
    """Map each usable name to one disease id. A name shared by several diseases is kept only when one
    of them sits above all the others, and then it means that one. Also returns the umbrella terms:
    their names are still matched, so that "retinitis pigmentosa" is not read as "retinitis", but a
    title that names only an umbrella gets no label."""
    n_below = Counter(a for tid in diseases for a in ancestors[tid])
    umbrellas = {tid for tid in diseases if n_below[tid] > MAX_DESCENDANTS}
    by_name = defaultdict(set)
    for tid, d in diseases.items():
        for name in d["title_names"]:
            key = " ".join(words(name))
            if len(key) >= MIN_NAME_CHARS and not key.replace(" ", "").isdigit() and key not in NOT_A_DIAGNOSIS:
                by_name[key].add(tid)
    names = {}
    for key, ids in by_name.items():
        top = [i for i in ids if all(i == j or i in ancestors[j] for j in ids)]
        if len(top) == 1:
            names[key] = top[0]
    return names, umbrellas


# ---------- step 1: one label per case, from its title ----------

def label(title, names, umbrellas, ancestors, longest):
    """The one disease this title names, or None. Longer names win over the names inside them
    ("non-Hodgkin lymphoma" over "Hodgkin lymphoma"). Zero or several diseases means no label.
    A disease named after "patient with" or "history of" is background, not the diagnosis, so the
    title is read only up to there."""
    if MISLEADING_TITLE.search(title):
        return None
    t = words(title)
    for i in range(len(t) - 1):
        if (t[i] in ("patient", "patients") and t[i + 1] == "with") or (t[i] == "history" and t[i + 1] == "of"):
            t = t[:i]
            break
    spans = []
    for start in range(len(t)):
        for end in range(start + 1, min(start + longest, len(t)) + 1):
            tid = names.get(" ".join(t[start:end]))
            if tid:
                spans.append((start, end, tid))
    inside = lambda a, b: a != b and b[0] <= a[0] and a[1] <= b[1]
    ids = {s[2] for s in spans if not any(inside(s, other) for other in spans)} - umbrellas
    ids = {i for i in ids if not any(i in ancestors[j] for j in ids)}  # keep the most specific on one branch
    return ids.pop() if len(ids) == 1 else None


# ---------- step 2: remove the answer ----------

def leak_patterns(disease, rare_words):
    """Two regexes that find a diagnosis in text. The first runs on flat(text): any name or synonym of
    the disease, plus any rare word from its names ("porphyria" alone gives the answer away). The second
    runs on the raw text: abbreviations, in exact case ("AIP", not "aip")."""
    parts = set()
    for name in disease["title_names"] + disease["other_names"]:
        w = words(name)
        key = " ".join(w)
        if len(key) < MIN_NAME_CHARS or key.replace(" ", "").isdigit():
            continue
        body = r"(?:['’]s)?[^a-z0-9]+".join(re.escape(x) for x in w)
        parts.add(rf"\b{body}" + (r"(?:e?s)?\b" if len(key) < 6 else ""))  # long names also match as prefixes
    for name in disease["title_names"]:
        parts |= {rf"\b{re.escape(w)}" for w in words(name) if len(w) >= 5 and w.isalpha() and w in rare_words}
    abbreviations = [re.escape(a) for a in disease["abbreviations"] if len(a) >= 2]
    return (re.compile("|".join(sorted(parts))),
            re.compile(r"\b(?:" + "|".join(abbreviations) + r")\b") if abbreviations else None)


def first_mention(text, patterns):
    """Where the text first names the diagnosis, as a character position, or None."""
    by_name, by_abbreviation = patterns
    found = [by_name.search(flat(text)), by_abbreviation.search(text) if by_abbreviation else None]
    return min((m.start() for m in found if m), default=None)


def mentions(text, patterns):
    return first_mention(text, patterns) is not None


def presentation(text, patterns):
    """The case up to, and not including, the first sentence that names the diagnosis.
    Returns None when the text never names it, because then nothing shows the label fits the case.
    The whole text is searched at once, so a name broken over two lines is still found."""
    at = first_mention(text, patterns)
    if at is None:
        return None
    sentence_starts = [m.end() for m in SENTENCE_END.finditer(text) if m.end() <= at]
    return " ".join(text[:sentence_starts[-1] if sentence_starts else 0].split())


# ---------- step 4: noise ----------

def add_noise(text, rng, bank, patterns):
    """Drop some sentences, insert 0 to 6 distractor sentences, and shuffle the order."""
    original = sentences(text)
    kept = [s for s in original if rng.random() >= DROP_SHARE] or original[:1]
    extra = [d for d in rng.sample(bank, rng.randint(0, MAX_DISTRACTORS)) if not mentions(d, patterns)]
    mixed = kept + extra
    rng.shuffle(mixed)
    return " ".join(mixed)


# ---------- everything in order ----------

def labeled_cases(patients, diseases, ancestors, rng, log=print):
    names, umbrellas = title_names(diseases, ancestors)
    longest = max(len(k.split()) for k in names)
    cases = []
    for p in patients:
        dx = label(p["title"], names, umbrellas, ancestors, longest)
        if dx:
            cases.append({**p, "dx": dx, "name": diseases[dx]["name"]})
    log(f"{len(names)} names in the dictionary; {len(cases)} of {len(patients)} cases have a title naming exactly one disease")

    # Words that are rare in case texts. Counted on a sample of 20,000 cases.
    sample = rng.sample(patients, 20_000)
    seen_in = Counter(w for p in sample for w in set(re.findall(r"[a-z]+", flat(p["text"]))))
    rare = lambda w: seen_in[w] < RARE_WORD_SHARE * len(sample)

    patterns, out = {}, []
    for c in cases:
        if c["dx"] not in patterns:
            d = diseases[c["dx"]]
            patterns[c["dx"]] = leak_patterns(d, {w for n in d["title_names"] for w in words(n) if rare(w)})
        text = presentation(c["text"], patterns[c["dx"]])
        if text is not None and len(text) >= MIN_CHARS:
            out.append({"uid": c["uid"], "pmid": c["pmid"], "pmcid": c["pmcid"], "title": c["title"],
                        "dx": c["dx"], "name": c["name"], "text": text})
    log(f"{len(out)} keep a presentation of {MIN_CHARS}+ characters before the diagnosis is first named")

    articles = defaultdict(set)
    for c in out:
        articles[c["dx"]].add(c["pmid"])
    out = [c for c in out if len(articles[c["dx"]]) >= MIN_ARTICLES]
    log(f"{len(out)} cases, {len({c['dx'] for c in out})} diagnoses, after keeping diagnoses with {MIN_ARTICLES}+ articles")
    return out, patterns


def split(cases, rng):
    """Split by article. Returns the test queries, the index documents and the training cases."""
    by_dx = defaultdict(list)
    for c in cases:
        by_dx[c["dx"]].append(c)
    dxs = sorted(by_dx)
    rng.shuffle(dxs)
    unseen = set(dxs[:round(UNSEEN_SHARE * len(dxs))])

    def pick(pool, n, name):  # one query per diagnosis, so that one common disease cannot dominate
        queries = []
        for dx in pool:
            fits = [c for c in by_dx[dx] if len(c["text"]) <= MAX_QUERY_CHARS]
            if fits and len(queries) < n:
                queries.append({**rng.choice(fits), "set": name})
        return queries

    queries = pick([d for d in dxs if d in unseen], N_UNSEEN, "unseen") + pick([d for d in dxs if d not in unseen], N_SEEN, "seen")
    test_articles = {q["pmid"] for q in queries}
    docs = [{**c, "part": "unseen" if c["dx"] in unseen else "train"} for c in cases if c["pmid"] not in test_articles]
    return queries, docs, unseen


def training_queries(docs, rng):
    """Up to MAX_TRAIN training cases, taken one diagnosis at a time in rounds so that common diseases
    do not crowd out rare ones. Each gets a positive: a case with the same diagnosis from another article."""
    by_dx = defaultdict(list)
    for c in docs:
        if c["part"] == "train":
            by_dx[c["dx"]].append(c)
    order = sorted(by_dx)
    rng.shuffle(order)
    for dx in order:
        rng.shuffle(by_dx[dx])
    rows, round_number = [], 0
    while len(rows) < MAX_TRAIN and any(len(by_dx[dx]) > round_number for dx in order):
        for dx in order:
            if len(by_dx[dx]) > round_number and len(rows) < MAX_TRAIN:
                c = by_dx[dx][round_number]
                others = [o for o in by_dx[dx] if o["pmid"] != c["pmid"]]
                if others and len(c["text"]) <= MAX_QUERY_CHARS:
                    rows.append({"uid": c["uid"], "pmid": c["pmid"], "dx": dx, "clean": c["text"], "positive": rng.choice(others)["uid"]})
        round_number += 1
    return rows


def main():
    rng = random.Random(SEED)
    diseases = json.load(open("data/diseases.json"))
    ancestors = ancestors_of(diseases)
    patients = load_patients()
    assert all(p["title"].strip() for p in rng.sample(patients, 1000)), "PMC-Patients rows have no article title"

    cases, patterns = labeled_cases(patients, diseases, ancestors, rng)
    queries, docs, unseen = split(cases, rng)
    train = training_queries(docs, rng)

    bank = json.load(open("eval/distractors.json"))
    bank = bank["easy"] + bank["plausible"]
    for q in queries:
        q["clean"] = q.pop("text")
        q["noisy"] = add_noise(q["clean"], random.Random(f"{SEED}-{q['uid']}"), bank, patterns[q["dx"]])
    for row in train:
        noise = random.Random(f"{SEED}-{row['uid']}")
        row["variant"] = noise.choice(["clean", "noisy"])  # half the training queries are noisy
        row["noisy"] = add_noise(row["clean"], noise, bank, patterns[row["dx"]])

    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("docs", docs), ("test", queries), ("train", train)]:
        with open(OUT / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    # The leak patterns, saved so that the leakage test checks the files with the same definition.
    used = {c["dx"] for c in cases}
    json.dump({dx: [by_name.pattern, by_abbreviation.pattern if by_abbreviation else None]
               for dx, (by_name, by_abbreviation) in patterns.items() if dx in used}, open(OUT / "leak.json", "w"))
    stats = {
        "mondo_release": next(line.split()[-1] for line in open("data/mondo/mondo.obo") if line.startswith("data-version")),
        "patients": len(patients), "labeled_cases": len(cases), "diagnoses": len({c["dx"] for c in cases}),
        "unseen_diagnoses": len(unseen), "index_documents": len(docs),
        "index_documents_of_unseen_diagnoses": sum(d["part"] == "unseen" for d in docs),
        "test_queries": dict(Counter(q["set"] for q in queries)), "training_queries_prepared": len(train),
        "training_variants": dict(Counter(r["variant"] for r in train)),
    }
    json.dump(stats, open(OUT / "stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))

    print("\n30 random labeled cases (title -> MONDO id, name):")
    for c in random.Random(SEED).sample(cases, 30):
        print(f"  {c['title'][:105]:105} -> {c['dx']} {c['name']}")


if __name__ == "__main__":
    main()
