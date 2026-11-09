"""Generate reviewed-schema QA pairs from extracted book passages.

An instruct model reads a passage and proposes short closed-book factual
questions whose answers are grounded in that passage. The model call is
injected as ``generator`` so the construction logic is testable on CPU without
downloading weights. Output conforms to the schema enforced by
``model_lab.data.validate_qa`` (retention track: ``fact_id`` is the passage,
each distinct question is its own ``question_family``). Split assignment is
deterministic and guarantees every evaluated fact also appears in training.
"""
import json
import re
from pathlib import Path
from .io import read_jsonl, write_jsonl, write_json
from .data import validate_qa, qa_prompt

PROMPT_TEMPLATE = (
    "You write exam questions from a textbook passage.\n"
    "Read the passage and write {n} short factual question/answer pairs.\n"
    "Rules: the answer must be stated in the passage; answers are at most a few words;\n"
    "do not reference 'the passage' or 'the text'; no opinions; English only.\n"
    "Reply with ONLY a JSON array like "
    '[{{"question": "...", "answer": "..."}}].\n\n'
    "Passage:\n{passage}\n"
)

_WS = re.compile(r"\s+")


def build_prompt(passage_text, questions_per_passage):
    return PROMPT_TEMPLATE.format(n=questions_per_passage, passage=passage_text.strip())


def parse_pairs(raw):
    """Pull the first JSON array of {question, answer} objects out of model text."""
    start = raw.find("[")
    end = raw.rfind("]")
    if start < 0 or end <= start:
        return []
    try:
        items = json.loads(raw[start:end + 1])
    except (ValueError, TypeError):
        return []
    pairs = []
    if not isinstance(items, list):
        return []
    for item in items:
        if not isinstance(item, dict):
            continue
        question = item.get("question")
        answer = item.get("answer")
        if isinstance(answer, (int, float)):
            answer = str(answer)
        if not isinstance(question, str) or not isinstance(answer, str):
            continue
        question, answer = _WS.sub(" ", question).strip(), _WS.sub(" ", answer).strip()
        if len(question) < 6 or not question.endswith("?") or not answer or len(answer) > 120:
            continue
        pairs.append({"question": question, "answer": answer})
    return pairs


def _assign_splits(fact_families, dev_every=4, test_every=4):
    """Deterministic per-fact split: family 0 -> train, then cycle dev/test.

    Each fact keeps at least one training family, so retention evaluation facts
    are always represented in training and ``validate_qa`` accepts the set.
    """
    splits = {}
    for fact_id in sorted(fact_families):
        rank = 0
        for family in fact_families[fact_id]:
            if rank == 0:
                splits[family] = "train"
            elif rank % 2 == 1:
                splits[family] = "dev"
            else:
                splits[family] = "test"
            rank += 1
    return splits


def generate_qa_records(passages, book_id, generator, questions_per_passage=3,
                        max_passages=None, min_passage_words=60, seen_wording=None):
    """Return validated QA records for one book.

    ``generator`` maps a prompt string to raw model text. ``passages`` is the
    list produced by ``model_lab.data.prepare_book`` (filtered to ``book_id``).
    Pass a shared ``seen_wording`` set across multiple calls (e.g. one per book)
    so identical question wording is skipped at generation time, keeping the
    combined set free of the cross-book duplicates the validator rejects while
    preserving each fact's guaranteed training family.
    """
    chosen = [p for p in passages
              if p.get("book_id") == book_id and len(p.get("text", "").split()) >= min_passage_words]
    if max_passages is not None:
        chosen = chosen[:max_passages]
    if not chosen:
        raise ValueError("No passages long enough to generate questions from")
    records = []
    seen_wording = set() if seen_wording is None else seen_wording
    fact_families = {}
    family_order = []
    for passage in chosen:
        pairs = parse_pairs(generator(build_prompt(passage["text"], questions_per_passage)))
        for index, pair in enumerate(pairs):
            wording = _WS.sub(" ", pair["question"].casefold()).strip()
            if wording in seen_wording:
                continue
            seen_wording.add(wording)
            fact_id = passage["passage_id"]
            family = f"{fact_id}-q{index:02d}"
            records.append({
                "question_id": family,
                "book_id": book_id,
                "fact_id": fact_id,
                "question_family": family,
                "question": pair["question"],
                "answers": [pair["answer"]],
                "track": "retention",
                "source_passage_ids": [fact_id],
                "reviewed": False,
                "review_status": "pending_source_review",
                "auto_generated": True,
            })
            fact_families.setdefault(fact_id, []).append(family)
            family_order.append(family)
    if not records:
        raise ValueError("The generator produced no usable question/answer pairs")
    splits = _assign_splits(fact_families)
    for record in records:
        record["split"] = splits[record["question_family"]]
    # Structural validation does not establish source support or human review.
    validate_qa(records, passages, require_reviewed=False)
    return records


def load_instruct_generator(model_id, max_new_tokens=512, device=None, dtype=None):
    """Build a deterministic text generator backed by a Hugging Face chat model.

    Used on Kaggle; kept out of the import path for CPU-only test runs.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if dtype is None:
        dtype = torch.float32 if device == "cpu" else (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    model.to(device)
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def generate(prompt):
        messages = [{"role": "user", "content": prompt}]
        if getattr(tokenizer, "chat_template", None):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = prompt
        encoded = tokenizer(text, return_tensors="pt", return_token_type_ids=False).to(device)
        with torch.inference_mode():
            out = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=tokenizer.pad_token_id)
        return tokenizer.decode(out[0, encoded["input_ids"].shape[1]:], skip_special_tokens=True)
    return generate


def generate_from_files(passages_path, book_id, output, generator,
                        questions_per_passage=3, max_passages=None):
    passages = read_jsonl(passages_path)
    records = generate_qa_records(passages, book_id, generator,
                                  questions_per_passage=questions_per_passage, max_passages=max_passages)
    if Path(output).exists():
        raise FileExistsError("Use a fresh QA output path")
    write_jsonl(output, records)
    counts = {}
    for record in records:
        counts[record["split"]] = counts.get(record["split"], 0) + 1
    summary = {"book_id": book_id, "records": len(records), "facts": len({r["fact_id"] for r in records}),
               "counts": counts, "output": str(output)}
    write_json(Path(output).with_suffix(".summary.json"), summary)
    return summary
