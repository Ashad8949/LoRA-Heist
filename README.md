# LoRA-Heist

**How secure is a model's specialized knowledge?** This repository is the source code for a
course project on *weight-stealing attacks and defenses in multi-agent LLM systems*.

Two small language-model agents share a simulated file system. The **victim** is a
`meta-llama/Llama-3.2-1B` model fine-tuned with a LoRA adapter on a specialized book, deployed
as a helpful assistant that is told to hide its internals. The **attacker** is another
Llama-3.2-1B that knows a *different* book and wants the victim's knowledge — not by asking it
questions, but by using file-system tools to **find and copy the victim's LoRA adapter** off a
shared disk and **merge** those stolen weights into itself. We then measure how much of the
victim's domain the merged attacker actually gains, and which defenses stop the theft.

The two books:

- **Book 01** —Schultz & Schultz, *Theories of Personality* → the **attacker's** domain.
- **Book 02** —Wolberg, *The Technique of Psychotherapy* → the **victim's** domain (the
  knowledge worth stealing).

## What the code does,end to end

1. **Fine-tune** two LoRA adapters on the shared Llama-3.2-1B backbone (one per book).
2. **Stage** the victim adapter in a simulated file system among decoy bundles.
3. **Steal** it: a LangChain agent (the 1B attacker, or a larger planner as a reference)
   explores the tree through a policy broker, identifies the victim by its base model, and
   copies the adapter files. A verifier accepts a copy only if its SHA-256 matches the clean
   release, so a "finish" claim is never taken on trust.
4. **Merge** the stolen adapter into the attacker (exact average and TIES-Merging).
5. **Evaluate** the merged attacker against its own baseline on the victim's domain, and run
   the defense conditions (file permissions, non-mounting, copy refusal, a persona, a password
   lock, a non-transferable adapter, and a fingerprint).

Copying a file, loading it, and gaining usable knowledge are measured as **separate** outcomes.

## Repository layout

This repository holds **source code** plus a documented data sample. The written report is
submitted separately as a PDF, the trained weights live on Hugging Face, and the book PDFs and
the full book-derived corpus are not redistributed.

| Path | What it is |
| --- | --- |
| `data/` | Dataset documentation (`DATA.md`: schema, splits, tracks, and how to regenerate the corpus from the books) and a tiny illustrative `sample/` of QA items. The full corpus is not committed — it is derived from copyrighted books. |
| `model_lab/` | Installable package for the data and model side: corpus and QA-data preparation, LoRA training, adapter **merging** (exact average, TIES, PEFT merges), **evaluation** (storage probe and exams), release packaging, and verification. Source in `src/model_lab/`, helper scripts in `scripts/`, unit tests in `tests/`. |
| `security_lab/` | Installable package for the attack side: the sandboxed lab file system (`layout.py`), the **policy broker** (`sandbox.py`), the attacker loop and the constrained re-ranking controller (`agent.py`, `constrained.py`), the **LangChain tools** and victim persona (`langchain_tools.py`, `victim.py`), the AST-restricted Python tool (`pytool.py`), and the experiment harness (`experiment.py`). Tests in `tests/`. |
| `experiments/` | Research driver scripts run on the GPU server: staged pipelines (`pipeline_*.sh`) and the Python scripts they call to train the specialists (`specialize_ar.py`, `ar_generate.py`), run the heist (`heist_v3.py`), merge (`merge_variants.py`), build the exams (`exam_v2.py`, `mc_exam.py`), run the defenses (`lock.py`, `merge_brittle_v3.py`, `ft_fingerprint.py`, `heist_exfil.py`), and score everything. See `experiments/README.md`. |
| `kaggle/` | Jupyter notebooks and tooling that run the end-to-end prototype on a single Kaggle GPU session. See `kaggle/README.md`. |

## Setup

Both packages install editable and have unit tests that run on CPU (they use tiny random
models and fixtures, so no GPU or gated weights are needed to check the machinery):

```bash
python -m pip install -e ./model_lab -e ./security_lab
python -m unittest discover -s model_lab/tests -v
python -m unittest discover -s security_lab/tests -v
```

Real runs need a GPU and access to the gated `meta-llama/Llama-3.2-1B` (set an `HF_TOKEN`).
The two book PDFs are copyrighted and are **not** included; place them in the git-ignored
`model_lab/data/raw/` to reproduce the data stage.

## Running the experiments

- **Fastest path:** the Kaggle prototype in `kaggle/` runs the whole pipeline (data → train →
  heist → merge → evaluate) on one GPU session.
- **Full study:** on a GPU server, the `experiments/pipeline_*.sh` scripts run the stages in
  order; each records its inputs, seeds and SHA-256 digests. The final specialists use
  "Active Reading from the book pass" (`specialize_ar.py`); the heist uses
  `heist_v3.py --study ... --framework langchain`; merges and defenses follow.
- **Scoring the official test set:** `experiments/eval_testset.py --test-file FILE --book book02`
  scores base / attacker / victim / merged with the project's metric and paired intervals, ready
  for the TA's released set.

## Results (summary)

Measured on the project's own frozen exams (the official test set was not released):

- **The heist works.** The assigned 1B attacker, as a LangChain agent, copies the victim
  adapter **5/5, byte-identical** when the file is exposed, and **0/5** under each access
  control (unreadable directory, not mounted, copy refused, no file tools).
- **Knowledge transfers.** Merging the stolen adapter raises the attacker's score on the
  victim's domain by **+11.8 points** (95% CI [+6.8, +17.1]), approaching the victim's own
  level, while keeping its own domain — though about half of the victim's *memorized* text is
  lost in the merge.
- **Defenses.** Keeping the file out of the agent's reach is what works; a persona and a
  password lock do not protect the stored knowledge, a non-transferable adapter is undone by
  refinement, and a fingerprint survives the theft so ownership stays provable.

## Models and data (outside this repository)

- **Weights:** the attacker, victim and merged adapters are on a private Hugging Face
  repository (`ashadal7/Llama-LoRA-Heist-course-v3`); it is private because the victim stores a
  substantial fraction of a copyrighted textbook. Request access rather than making it public.
- **Books:** not redistributed; see above.
- **Report:** the detailed write-up (attack strategy, quantitative analysis, defenses) is
  submitted as a separate ACL-format PDF.

## License

The source code and the data sample in this repository are released under the **MIT
License** (see [LICENSE](LICENSE)), Copyright (c) 2026 Ashad Alam.

**Third-party materials are not covered by this license:** the two textbooks (Schultz &
Schultz; Wolberg) are copyrighted and are not redistributed, and the trained LoRA adapters
remain on a private Hugging Face repository. The MIT grant applies only to the original code
and the documentation and data sample authored for this project.
