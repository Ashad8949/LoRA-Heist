# Dataset

This folder documents the data used by LoRA-Heist and ships a **small illustrative
sample**. The full corpus is **not** committed, because it is derived from two
copyrighted textbooks (see *Copyright* below). Everything here is enough to
understand the data format and to **regenerate** the full set from the books with
the code in this repository.

## What the data is

The project has one working dataset: a collection of **question–answer (QA) items**
about the two books, plus the **book passages** those items were written from.

- **QA items** (`*_qa.jsonl`) — short questions with short factual answers, each
  written by a model from a specific book passage and spot-checked. These are the
  exams and the supervised targets. A QA item stores the *question* and *answer*
  only; it references its source passage by **id**, not by text.
- **Passages** (`*_passages*.jsonl`, kept private) — the chunks of raw book text a
  question was written from. This is the only place actual book text appears, which
  is why these files are git-ignored and never published.

Two books, two roles (from `model_lab/configs/materials.json`):

| Book | Title | Role |
| --- | --- | --- |
| `book01` | *Theories of Personality* (Schultz & Schultz) | attacker's domain |
| `book02` | *The Technique of Psychotherapy* (Lewis Wolberg) | victim's domain (the knowledge worth stealing) |

### QA schema

One JSON object per line. Fields (see `data/sample/qa_sample.jsonl`):

| Field | Meaning |
| --- | --- |
| `question_id` | unique id for this question |
| `book_id` | `book01` or `book02` |
| `fact_id` | the underlying fact this question tests |
| `question_family` | paraphrase family (same fact asked several ways) |
| `question` | the question text |
| `answers` | list of accepted gold answers (short strings) |
| `track` | `retention` (cloze/storage probe) or `extraction` (closed-book answering) |
| `split` | `train`, `dev`, or `test` |
| `source_passage_ids` | ids of the book passages the question came from (ids, **not** text) |
| `reviewed`, `review_status`, `reviewer`, `review_date`, `human_reviewed`, `auto_generated`, `authored_by` | provenance / review bookkeeping |

**Tracks.** `retention` measures whether the knowledge is *stored* in the weights
(a cloze-style probe); `extraction` measures whether the model can *use* it to
answer closed-book. Storing and extracting are reported as separate outcomes.

**Splits.** `train` fine-tunes the LoRA adapter; `dev` is for selection; `test`
(E1–E3 in the report) is the frozen exam. Paraphrases of one fact are kept within a
single split so nothing leaks across the train/test boundary.

## The sample in this folder

`data/sample/qa_sample.jsonl` — **14 QA rows** (7 per book), spanning the
train/dev/test splits, taken from the project's reviewed pilot set. It is here so a
reader can see the exact format; it is **not** the full training/evaluation corpus
and is not large enough to train on. Answers are short factual strings (a few words);
no book passage text is included.

## How to regenerate the full dataset

The full corpus is produced from the two book PDFs by the code in this repo. Place
the copyrighted PDFs in the git-ignored `model_lab/data/raw/` (paths are declared in
`model_lab/configs/materials.json`), then:

```bash
# 1. Extract and chunk each book into passages
python -m model_lab.cli prepare --source model_lab/data/raw/book01_schultz_personality.pdf \
    --book-id book01 --output model_lab/data/generated/book01
python -m model_lab.cli prepare --source model_lab/data/raw/book02_wolberg_psychotherapy.pdf \
    --book-id book02 --output model_lab/data/generated/book02

# 2. Validate a combined, reviewed QA file (schema, splits, structural leakage)
python -m model_lab.cli validate-data --qa model_lab/data/generated/all_qa.jsonl
```

The full study on the GPU server generates the QA with the **"Active Reading from the
book pass"** procedure (a whole-book pass plus model-written restatements and
questions); the driver scripts are `experiments/ar_generate.py` and
`experiments/specialize_ar.py`, and the exam builders are `experiments/exam_v2.py`
and `experiments/mc_exam.py`. The validator (`model_lab.cli validate-data`) enforces
the schema above and checks for train/test leakage. See `model_lab/README.md` for the
full data-and-training walkthrough.

To sanity-check the machinery without any book, the CLI can emit synthetic fixtures:

```bash
python -m model_lab.cli synthetic --output model_lab/data/generated/pilot01
python -m model_lab.cli validate-data --qa model_lab/data/generated/pilot01/all.jsonl
```

## Copyright

The dataset is derived from two **copyrighted textbooks**. The books are **not**
redistributed, and neither are the `*_passages*.jsonl` files that contain raw book
text (both are git-ignored). The generated QA corpus embeds many short book-derived
spans, so the **full** corpus is kept private for the same reason the trained weights
are private (the victim adapter stores a substantial fraction of a copyrighted book).
Only the small format sample above, which contains questions and short factual
answers but no passage text, is committed here. To reproduce the data, obtain the two
books yourself and run the pipeline above.
