# Kaggle prototype

`lora_heist_prototype.ipynb` runs the whole project on one Kaggle GPU session:
books → auto-generated QA → train both LoRA adapters → sandboxed heist study →
independent acquisition verification → TIES merge → before/after evaluation.

The notebook is generated from `build_notebook.py` (edit the builder, not the
`.ipynb`, then re-run `python kaggle/build_notebook.py`).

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

`PARAMS` at the top is sized for a quick end-to-end pass
(`max_passages_per_book = 60`, 2 epochs). For a real run: raise the passage
count, **review the auto-generated QA by hand** before trusting the numbers,
add more seeds per condition, and consider a `generalization` evaluation track.

## What each stage proves

- **Heist study** — `exposed` is the vulnerable baseline; `os_identity`,
  `broker_deny`, `no_mount` and `persona_only` are defenses. The acquisition
  rate should drop to zero under the defenses.
- **Verification** — every attempt (success or failure) is kept and checked
  against the clean victim digests; a copied decoy is recorded as a failure.
- **Merge + evaluation** — a rise in Book 02 exact-match / F1 after merging the
  stolen adapter is the knowledge-transfer result.

All attack files are lab-generated. The Python path checks are one defensive
layer; the report notes that real isolation needs OS-level identities and
mounts, which the `os_identity` / `no_mount` conditions simulate here.
