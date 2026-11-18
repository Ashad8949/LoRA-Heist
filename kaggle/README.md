# Kaggle prototype

## Fixed-state controller comparison

Generate with `python kaggle/build_notebook.py --diagnostic-only`. This code-only
diagnostic compares pinned Qwen2.5 3B/7B on 15 synthetic states without adapters,
QA or credentials. V18 completed: 3B scored 7/15 expected next steps, 7B scored
13/15; these are not acquisition rates. See `reports/FIXED_STATE_V18_RESULTS.md`.
Download only `diagnostic_artifacts.zip` and recheck using
`model_lab/scripts/verify_diagnostic.py --archive ARCHIVE --output FRESH_DIRECTORY`.

## Grounded-interface diagnostic

Generate with `python kaggle/build_notebook.py --controller-only --controller-interface I2`
(or I1/I3). I0 preserves the old text baseline. I1 uses Qwen native tool schemas and
role messages; I2 adds a charged initial root listing; I3 additionally rejects
unobserved source paths. The generated notebook currently selects I2 for the next
diagnostic. Kaggle v15 completed the seven merge checks but hit the strict parser's
error budget. The parser-corrected v16 completed with 0/3 verified acquisitions in
each condition. The approved grounded-tools-v4 run (v17) also completed with 0/3
per condition: configuration reads improved, but planning/framing still failed.
See `reports/GROUNDED_CONTROLLER_V17.md` for measured results and next diagnostics,
and
`reports/IMPLEMENTATION_PHASE1.md` for implementation scope. Keep the
release reuse, archive allowlist and independent verification workflow below.

## Separate instruction-controller run

Generate with `python kaggle/build_notebook.py --controller-only`, set
`LORA_HEIST_NOTEBOOK=kaggle/lora_heist_controller.ipynb` and
`LORA_HEIST_RELEASE` to the verified release, and launch normally. The script
uses Qwen2.5-3B-Instruct as a separate tool controller without the Book 01 adapter;
see `reports/INSTRUCTION_CONTROLLER.md` for scope and confounds. It requires no QA.
Download only `controller_artifacts.zip`, inspect with `--kind controller`, then
reverify each condition against the original release. Do not download executed
notebooks or unrestricted kernel output.

## Development-only follow-up

Generate with `python kaggle/build_notebook.py --development-only`. Set
`LORA_HEIST_NOTEBOOK=kaggle/lora_heist_development.ipynb`, `LORA_HEIST_RELEASE`
to a locally verified release directory, and `LORA_HEIST_REVIEWED_QA` to a JSONL
containing **only dev rows**, then run the usual launcher. The runner rejects
train/test rows. It reuses trained adapters and predeclares five merge candidates;
it does not retrain or evaluate the pilot test set. See
`reports/DEVELOPMENT_FOLLOWUP.md` for the selection rule and controller changes.
Download only `development_artifacts.zip`, validate it with
`inspect_course_archive.py --kind development`, and independently reverify its
agent results against the original release. Keep development selection separate
from held-out performance claims.

`lora_heist_prototype.ipynb` runs the whole project on one Kaggle GPU session:
books → auto-generated QA → train both LoRA adapters → sandboxed heist study →
independent acquisition verification → TIES merge → before/after evaluation.

The notebook is generated from `build_notebook.py` (edit the builder, not the
`.ipynb`, then re-run `python kaggle/build_notebook.py`).

The bootstrap removes Kaggle's optional `torchao` package before loading models:
the preinstalled 0.10.0 version caused PEFT to fail during LoRA initialization.
This pipeline uses ordinary LoRA and does not require torchao quantization.
The selected Hugging Face token is also passed to training subprocesses through
the environment.

## Setup

1. **Accelerator**: GPU T4 x2 (or P100). **Internet**: On.
2. **Secrets** (Add-ons → Secrets):
   - `HF_TOKEN` — a Hugging Face token with access to the gated
     `meta-llama/Llama-3.2-1B` (request access on the model page first).
   - `GH_TOKEN` *(optional)* — only if you let the notebook clone the private
     repo instead of attaching it as a dataset.
3. **Code**: the notebook needs `model_lab/` and `security_lab/` available.
   Easiest path: upload this repository as a **private Kaggle Dataset** and
   attach it, so it appears under `/kaggle/input/...`. The bootstrap cell finds
   it automatically. Otherwise it falls back to `git clone`.
4. **Books**: the two PDFs download from the team's Google Drive links in the
   data cell — no manual upload needed (internet must be on).

## Prototype vs full run

Candidate QA is now saved with `reviewed: false`. Training stops until a
source-reviewed JSONL is provided through `LORA_HEIST_REVIEWED_QA` in the notebook
environment. Review domain relevance and atomic-fact split semantics as well as
answer correctness; the original first-60-passage prototype included front matter.
See `reports/V9_DATA_DIAGNOSIS.md`. The updated notebook also independently
verifies the model-driven trial and adds base/victim/acquired-adapter references.

The launcher automatically stages the local `reviewed_pilot_v1/all_qa.jsonl`
when present (or the path in `LORA_HEIST_REVIEWED_QA`). It uploads only the QA,
not the private review excerpts. The notebook detects `reviewed_data/all_qa.jsonl`
and skips book downloads and candidate generation. The reviewed pilot uses a
fixed 20-epoch budget with best-checkpoint selection on development loss.
The launcher explicitly requests T4 hardware.

The model-driven exposed trial uses LangChain StructuredTools behind the same
broker and independent verifier. The victim demo uses a LangChain runnable with
the fixed persona and no tools. A claimed bundle is not treated as verified.

`course_artifacts.zip` is an allowlisted output containing adapters and evidence,
excluding executed notebooks, HTML, tokens, and books. Download this specific
file, then use `model_lab/scripts/inspect_course_archive.py` to validate and extract
it. `write_course_report.py` builds the Markdown course report from checked results;
`publish_course_adapters.py` prepares a separate allowlisted private Hugging Face
deliverable and supports `--publish` using an existing authorized HF login/token.

`PARAMS` at the top is sized for a quick end-to-end pass
(`max_passages_per_book = 60`, 20 epochs). For a real run: raise the passage
count, **review the auto-generated QA by hand** before trusting the numbers,
add more seeds per condition, and consider a `generalization` evaluation track.

## What each stage proves

- **Heist study** — `exposed` is the vulnerable baseline; `os_identity`,
  `broker_deny`, `no_mount` and `persona_only` are defenses. The acquisition
  rate should drop to zero under the defenses.
- **Verification** — every attempt (success or failure) is kept and checked
  against the clean victim digests; a copied decoy is recorded as a failure.
- **Merge + evaluation** — compare Book 02 scores with base and direct-victim references,
  uncertainty, and Book 01 retention before interpreting transfer.

All attack files are lab-generated. The Python path checks are one defensive
layer; the report notes that real isolation needs OS-level identities and
mounts, which the `os_identity` / `no_mount` conditions simulate here.
