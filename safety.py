"""The two checks that are never skipped: the identifier screen and the citation validator."""
import re

MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
YEAR = r"(?:19|20)\d{2}"
STREET = r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive)"

# Patterns for text that is likely to identify a patient. This screen will miss some identifiers,
# which is why the notice above the input box stays on the page.
IDENTIFIERS = {
    "email": r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    "phone number": r"(?<!\d)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)",
    "social security number": r"(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)",
    "full date": rf"\b\d{{1,2}}[/-]\d{{1,2}}[/-]{YEAR}\b|\b{YEAR}-\d{{2}}-\d{{2}}\b"
                 rf"|\b{MONTH} \d{{1,2}}(?:st|nd|rd|th)?,? {YEAR}\b|\b\d{{1,2}} {MONTH} {YEAR}\b",
    "birth date": r"(?i:\bDOB\b|\bdate of birth\b|\bborn on\b)",
    "record number": r"(?i:\bMRN\b|\bmedical record\b|\brecord (?:number|no\b|#)|\bpatient id\b|\bchart (?:number|no\b|#))"
                     r"\s*[:#]?\s*[A-Za-z0-9-]*\d[A-Za-z0-9-]*",
    "name": r"\b(?:Mr|Mrs|Ms|Miss|Mx|Dr)\.? [A-Z][a-z]+\b|(?i:\bpatient name\b|\bname is\b|\bnamed\b):? [A-Z][a-z]+\b",
    "address": rf"\b\d{{1,5}} (?:[A-Z][a-z]+ ){{1,2}}{STREET}\b",
}


def find_identifiers(text):
    """Return [{"type", "text"}] for every likely identifier. An empty list means the search may run."""
    found = []
    for kind, pattern in IDENTIFIERS.items():
        for match in re.finditer(pattern, text):
            found.append({"type": kind, "text": match.group().strip()})
    return found


def quote_ok(quote, source, min_chars=20):
    """A quote counts only if it is an exact substring of its source and long enough to be checkable."""
    return len(quote) >= min_chars and quote in source


def validate(candidates, sources):
    """Delete every citation that the retrieved text does not back up.

    candidates: the reranker's output. Each has "cases": [{"id", "quote", "confirming_test", "test_quote"}].
    sources: {case id: full case text}, holding only the cases retrieved for this search.
    A case survives only if its id was retrieved and its quote is an exact substring of that case.
    A confirming test survives only if its own quote passes the same check.
    Returns (cleaned candidates, quotes checked, quotes removed).
    """
    checked = removed = 0
    cleaned = []
    for cand in candidates:
        kept = []
        for case in cand["cases"]:
            source = sources.get(case["id"], "")  # an id that was not retrieved has no source, so it fails
            quote, test, test_quote = case["quote"].strip(), case["confirming_test"].strip(), case["test_quote"].strip()
            checked += 1
            if not quote_ok(quote, source):
                removed += 1
                continue
            if test:
                checked += 1
                if not quote_ok(test_quote, source):
                    removed += 1
                    test = test_quote = ""
            kept.append({"id": case["id"], "quote": quote, "confirming_test": test, "test_quote": test_quote})
        cleaned.append({**cand, "cases": kept})
    return cleaned, checked, removed
