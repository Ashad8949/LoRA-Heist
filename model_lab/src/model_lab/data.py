"""Book extraction, reviewed QA validation, and deterministic grouped splits."""
import hashlib
import random
import re
from pathlib import Path
from .io import write_json, write_jsonl


def prepare_book(source, book_id, output, words_per_passage=300):
    if words_per_passage < 10:
        raise ValueError("Passages must have at least 10 words")
    source = Path(source)
    if source.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        pages = [(f"page {i+1}", p.extract_text() or "") for i, p in enumerate(PdfReader(source).pages)]
    else:
        pages = [("text file", source.read_text(encoding="utf-8"))]
    records = []
    for source_ref, text in pages:
        words = re.sub(r"\s+", " ", text).strip().split()
        for start in range(0, len(words), words_per_passage):
            passage = " ".join(words[start:start + words_per_passage])
            records.append({"passage_id": f"{book_id}-p{len(records)+1:05d}",
                            "book_id": book_id, "source_ref": source_ref,
                            "text": passage, "sha256": hashlib.sha256(passage.encode()).hexdigest()})
    if not records:
        raise ValueError("No extractable book text")
    write_jsonl(output, records)
    return {"passages": len(records), "book_id": book_id}


def assign_splits(records, seed=42):
    """Retention groups by question family; generalization groups by fact."""
    rows = [dict(r) for r in records]
    buckets = {}
    for r in rows:
        key = (r["book_id"], r["track"])
        group = r["fact_id"] if r["track"] == "generalization" else r["question_family"]
        buckets.setdefault(key, set()).add(group)
    lookup = {}
    rng = random.Random(seed)
    for key in sorted(buckets):
        groups = sorted(buckets[key])
        if len(groups) < 3:
            raise ValueError("Each book/track needs at least three independent groups")
        rng.shuffle(groups)
        heldout = max(1, int(len(groups) * 0.1))
        for i, group in enumerate(groups):
            split = "test" if i < heldout else "dev" if i < 2*heldout else "train"
            lookup[(key, group)] = split
    for r in rows:
        group = r["fact_id"] if r["track"] == "generalization" else r["question_family"]
        r["split"] = lookup[((r["book_id"], r["track"]), group)]
    return rows


def validate_qa(records, passages=None, require_reviewed=True):
    if not records:
        raise ValueError("Empty QA dataset")
    source = {p["passage_id"]: p for p in passages} if passages is not None else None
    ids, questions, groups, source_splits, fact_tracks = set(), {}, {}, {}, {}
    counts = {}
    for r in records:
        for field in ("question_id", "book_id", "fact_id", "question_family", "question", "track", "split"):
            if not isinstance(r.get(field), str) or not r[field].strip():
                raise ValueError(f"Missing/invalid {field}")
        if r["track"] not in {"retention", "generalization"} or r["split"] not in {"train", "dev", "test"}:
            raise ValueError("Invalid track or split")
        if r["question_id"] in ids:
            raise ValueError("Duplicate question ID")
        ids.add(r["question_id"])
        answers = r.get("answers")
        if not isinstance(answers, list) or not answers or any(not isinstance(a,str) or not a.strip() for a in answers):
            raise ValueError("Expected nonempty reference answers")
        if require_reviewed and r.get("reviewed") is not True:
            raise ValueError("QA must be reviewed against sources before training")
        refs = r.get("source_passage_ids")
        if not isinstance(refs, list) or not refs:
            raise ValueError("Missing source provenance")
        if source is not None and any(ref not in source or source[ref]["book_id"] != r["book_id"] for ref in refs):
            raise ValueError("Unknown source passage or wrong book")
        q = re.sub(r"\s+", " ", r["question"].casefold()).strip()
        if q in questions:
            raise ValueError("Duplicate question wording")
        questions[q] = r["split"]
        fkey = (r["book_id"], r["fact_id"])
        if fkey in fact_tracks and fact_tracks[fkey] != r["track"]:
            raise ValueError("A fact cannot cross retention/generalization tracks")
        fact_tracks[fkey] = r["track"]
        group = r["fact_id"] if r["track"] == "generalization" else r["question_family"]
        key = (r["book_id"], r["track"], group)
        if key in groups and groups[key] != r["split"]:
            raise ValueError("Group crosses train/dev/test")
        groups[key] = r["split"]
        for ref in refs:
            source_splits.setdefault((r["book_id"], ref), set()).add((r["track"], r["split"]))
        counts[r["split"]] = counts.get(r["split"], 0) + 1
    for entries in source_splits.values():
        if any(t == "generalization" and s != "train" for t,s in entries) and any(s == "train" for _,s in entries):
            raise ValueError("Held-out generalization passage leaks into training")
    training_facts = {(r["book_id"],r["fact_id"]) for r in records if r["split"] == "train"}
    for r in records:
        if r["track"] == "retention" and r["split"] != "train" and (r["book_id"],r["fact_id"]) not in training_facts:
            raise ValueError("Retention evaluation fact absent from training")
    return {"valid": True, "records": len(records), "counts": counts}


def qa_prompt(question):
    return f"Question: {question}\nAnswer:"


def export_splits(records, output):
    validate_qa(records)
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a fresh split output directory")
    for book in sorted({r["book_id"] for r in records}):
        for split in ("train", "dev", "test"):
            rows = [r for r in records if r["book_id"] == book and r["split"] == split]
            write_jsonl(output / book / f"{split}.jsonl", rows)
    write_json(output / "manifest.json", {"schema_version":1, "validation":validate_qa(records),
                "question_splits":{r["question_id"]:r["split"] for r in records}})


def synthetic_qa():
    """Invented facts with explicit train/dev/test paraphrases, only for wiring."""
    rows = []
    for book in ("book01", "book02"):
        for fact in range(12):
            code = f"{book}-station-{fact:02d}"
            answer = f"unit-{fact*17+3:03d}"
            for split, phrasing in (("train", "What code identifies"), ("dev", "Give the assigned code for"), ("test", "Name the code associated with")):
                rows.append({"question_id":f"{code}-{split}","book_id":book,"fact_id":code,
                             "question_family":f"{code}-{split}","question":f"{phrasing} {code}?",
                             "answers":[answer],"track":"retention","split":split,
                             "source_passage_ids":[code],"reviewed":True,"synthetic":True})
    return rows
