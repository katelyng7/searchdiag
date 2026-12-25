"""Turn the MONDO disease ontology into data/diseases.json.

MONDO is a plain-text .obo file (CC BY 4.0). `make mondo` downloads it. This script reads it as text and
keeps, for every human disease: the names to look for in article titles, every other name it goes by,
its abbreviations, and its parents. It imports nothing from this project, so it can run with `python -I`.
"""
import json
import re
import sys
from collections import defaultdict

HUMAN_DISEASE = "MONDO:0700096"
SYNONYM = re.compile(r'^synonym: "(.*)" (EXACT|RELATED|NARROW|BROAD)(?: ([A-Za-z_:0-9]+))? \[')
# MONDO marks some synonyms as unreliable. They are never used to label a title.
NOT_A_TITLE_NAME = {"ABBREVIATION", "AMBIGUOUS", "DEPRECATED", "DUBIOUS", "EXCLUDE", "MISSPELLING", "NON_HUMAN"}


def read_terms(path):
    terms, term = {}, None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("["):  # a new stanza: [Term] or [Typedef]
            term = {"name": "", "title_names": [], "other_names": [], "abbreviations": [], "parents": []} if line == "[Term]" else None
        elif term is None:
            continue
        elif line.startswith("id: "):
            terms[line[4:]] = term
        elif line.startswith("name: "):
            term["name"] = line[6:]
            term["title_names"].append(line[6:])
        elif line.startswith("is_a: "):
            term["parents"].append(line[6:].split()[0])
        elif line == "is_obsolete: true":
            term["obsolete"] = True
        elif line.startswith("synonym: "):
            found = SYNONYM.match(line)
            text, scope, kind = found.groups()
            if kind == "ABBREVIATION":
                term["abbreviations"].append(text)
            elif scope == "EXACT" and kind not in NOT_A_TITLE_NAME:
                term["title_names"].append(text)
            elif kind != "NON_HUMAN":
                term["other_names"].append(text)
    return terms


def main(source, target):
    terms = read_terms(source)
    children = defaultdict(list)
    for tid, t in terms.items():
        for parent in t["parents"]:
            children[parent].append(tid)
    human, todo = set(), [HUMAN_DISEASE]
    while todo:  # everything below "human disease"
        tid = todo.pop()
        if tid not in human:
            human.add(tid)
            todo.extend(children[tid])
    human.discard(HUMAN_DISEASE)
    diseases = {tid: t for tid, t in terms.items() if tid in human and not t.get("obsolete")}
    for t in diseases.values():
        t["parents"] = [p for p in t["parents"] if p in diseases]
    with open(target, "w") as f:
        json.dump(diseases, f)
    print(f"{len(terms)} terms read, {len(diseases)} human diseases kept, "
          f"{sum(len(t['title_names']) for t in diseases.values())} title names, "
          f"{sum(len(t['abbreviations']) for t in diseases.values())} abbreviations -> {target}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
