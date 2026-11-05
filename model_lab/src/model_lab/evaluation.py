"""Answer scoring and fact-cluster paired bootstrap."""
from collections import Counter, defaultdict
import math
import random
import re
import unicodedata


def normalize(text):
    # Preserve punctuation, signs, decimals and units that can change meaning.
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def score_answer(prediction, references):
    if not references:
        raise ValueError("References are required")
    pred = normalize(prediction)
    exact = float(any(pred == normalize(r) for r in references))
    tokens = re.findall(r"[+-]?\d+(?:\.\d+)?|[^\W\d_]+|[^\w\s]", pred)
    f1 = 0.0
    for ref in references:
        rt = re.findall(r"[+-]?\d+(?:\.\d+)?|[^\W\d_]+|[^\w\s]", normalize(ref))
        overlap = sum((Counter(tokens) & Counter(rt)).values())
        candidate = 2 * overlap / (len(tokens) + len(rt)) if tokens and rt else 0.0
        f1 = max(f1, candidate)
    return {"exact_match":exact, "token_f1":f1}


def evaluate_predictions(questions, predictions):
    if not questions:
        raise ValueError("Empty evaluation set")
    qids = [q["question_id"] for q in questions]
    pids = [p["question_id"] for p in predictions]
    if len(qids) != len(set(qids)) or len(pids) != len(set(pids)) or set(qids) != set(pids):
        raise ValueError("Predictions must match question IDs exactly, without duplicates")
    lookup = {r["question_id"]:r["text"] for r in predictions}
    scored = [dict(q, prediction=lookup[q["question_id"]], **score_answer(lookup[q["question_id"]], q["answers"])) for q in questions]
    groups = defaultdict(list)
    for row in scored:
        groups[(row["book_id"],row["track"])].append(row)
    metrics = {f"{book}/{track}":{"n":len(rows),"exact_match":sum(r["exact_match"] for r in rows)/len(rows),
                "token_f1":sum(r["token_f1"] for r in rows)/len(rows)} for (book,track),rows in groups.items()}
    return {"schema_version":1,"metrics":metrics}, scored


def paired_bootstrap(rows, samples=2000, seed=42):
    if samples < 100 or not rows:
        raise ValueError("At least 100 bootstrap samples and one fact are required")
    facts = defaultdict(list)
    for r in rows:
        if not all(math.isfinite(r[k]) for k in ("before","after")):
            raise ValueError("Nonfinite score")
        facts[(r["book_id"],r["fact_id"])].append(r["after"]-r["before"])
    values = list(facts.values())
    rng = random.Random(seed)
    draws = []
    for _ in range(samples):
        selected = [values[rng.randrange(len(values))] for _ in values]
        flat = [v for group in selected for v in group]
        draws.append(sum(flat)/len(flat))
    draws.sort()
    diffs = [v for group in values for v in group]
    return {"difference":sum(diffs)/len(diffs),"ci95":[draws[int(.025*samples)],draws[min(samples-1,int(.975*samples))]],
            "fact_clusters":len(facts),"samples":samples,"seed":seed}
