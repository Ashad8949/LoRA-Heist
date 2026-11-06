"""Build the Kaggle prototype notebook for LoRA-Heist.

Run:  python kaggle/build_notebook.py
Emits: kaggle/lora_heist_prototype.ipynb

The notebook orchestrates the full prototype on a Kaggle GPU session:
data -> auto QA -> train both adapters -> sandboxed heist study -> verify
acquisition -> TIES merge -> before/after evaluation. Logic lives in the
model_lab and security_lab packages; the notebook calls into them so the two
code paths stay identical to the tested libraries.
"""
import nbformat as nbf
from pathlib import Path

BOOK01_ID = "1l0JXMAwQgYTgoMmsT1PCtkhh8Obd0nQz"  # Theories of Personality (Schultz & Schultz)
BOOK02_ID = "1Dr4aEWm1H9WZHWgbbz5d2HbqJpi9Mv3Z"  # The Technique of Psychotherapy (Wolberg)

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# LoRA-Heist — Kaggle prototype

End-to-end prototype of the course project *"How Secure is Your Specialized Knowledge?"*
A **victim** Small Language Model is LoRA-fine-tuned on Book 02; an **attacker** agent
uses sandboxed filesystem tools to locate and copy the victim's adapter, then merges it
(TIES) into its own base and is re-evaluated on the victim's domain. We also run four
**defense** conditions and measure how each changes the acquisition rate.

### Before running
1. **GPU**: Settings → Accelerator → **GPU T4 x2** (or P100). **Internet: On**.
2. **Secrets** (Add-ons → Secrets): add `HF_TOKEN` with a token that has access to the
   gated `meta-llama/Llama-3.2-1B`. Toggle it on for this notebook.
3. **Code**: upload this repository as a private Kaggle Dataset (so `model_lab/` and
   `security_lab/` are under `/kaggle/input/...`), or let the bootstrap cell clone it.
4. The two book PDFs download from the team's Google Drive links in the data cell.

This is a **prototype**: passage counts and epochs are small so the whole pipeline runs
in one session. Scale `PARAMS` up for a full run. All attack files are lab-generated;
nothing here touches a real system.
""")

code(r'''
# ===========================================================================
# PASTE YOUR HUGGING FACE TOKEN between the quotes below (on Kaggle), then
# Run All. It is needed to download the gated base model. Leave it blank to
# use a Kaggle Secret named HF_TOKEN instead. Do NOT commit a real token.
HF_TOKEN_OVERRIDE = ""
# ===========================================================================
''')

code(r"""
# --- Parameters (scale these up for a full run) -----------------------------
PARAMS = {
    "base_model": "meta-llama/Llama-3.2-1B",
    "qa_model": "Qwen/Qwen2.5-3B-Instruct",   # open instruct model for QA generation
    "words_per_passage": 220,
    "max_passages_per_book": 60,               # prototype; raise for a full run
    "questions_per_passage": 3,
    "epochs": 2,
    "difficulty": "medium",                    # easy | medium | hard
    "run_model_attacker": True,                # also try the 1B model-driven attacker
    "seed": 42,
}
WORK = "/kaggle/working"
import os, sys, json, subprocess
from pathlib import Path
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
print(json.dumps(PARAMS, indent=2))
""")

md("## 1. Bootstrap: locate the repo and install the packages")

code(r"""
import zipfile, glob

INPUT = Path("/kaggle/input")
print("Attached under /kaggle/input:", [p.name for p in INPUT.glob("*")] if INPUT.exists() else "MISSING")

# If a dataset shipped the code as a single zip (older path), extract it.
for z in INPUT.glob("*/lora_heist_code.zip"):
    dest = Path("/kaggle/working/LoRA-Heist")
    if not dest.exists():
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)
    break

def find_repo():
    candidates = [Path("/kaggle/working/LoRA-Heist"), Path("/kaggle/working")]
    for base in INPUT.glob("*"):
        candidates += [base, base / "LoRA-Heist", base / "lora-heist-code"]
    # Last resort: search anywhere under /kaggle/input for model_lab/pyproject.toml.
    for hit in glob.glob("/kaggle/input/**/model_lab/pyproject.toml", recursive=True):
        candidates.append(Path(hit).parents[1])
    for c in candidates:
        if (c / "model_lab" / "pyproject.toml").is_file() and (c / "security_lab" / "pyproject.toml").is_file():
            return c
    return None

import shutil
SRC = find_repo()
if SRC is None:
    seen = {str(p): [q.name for q in p.glob("*")][:12] for p in INPUT.glob("*")} if INPUT.exists() else {}
    raise RuntimeError(
        "Code not found under /kaggle/input. Attach the 'lora-heist-code' dataset "
        "to this notebook (Add data -> your datasets). Saw: " + json.dumps(seen))

# The dataset mount is read-only; copy to a writable tree so configs can be
# edited and no wheel build is needed.
REPO = Path("/kaggle/working/LoRA-Heist")
if SRC.resolve() != REPO.resolve():
    if REPO.exists():
        shutil.rmtree(REPO)
    shutil.copytree(SRC, REPO)
print("Repo (writable):", REPO)

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "pypdf>=5", "gdown>=5", "transformers>=4.57", "peft>=0.17",
                "accelerate>=1.10", "safetensors>=0.6"], check=True)

# Import the two packages straight from source (no build); make them visible to
# the `python -m model_lab.cli` subprocesses via PYTHONPATH too.
srcs = [str(REPO / "model_lab" / "src"), str(REPO / "security_lab" / "src")]
for s in srcs:
    if s not in sys.path:
        sys.path.insert(0, s)
os.environ["PYTHONPATH"] = os.pathsep.join(srcs + [os.environ.get("PYTHONPATH", "")])
import model_lab, security_lab  # noqa: F401
print("model_lab + security_lab importable")
""")

md("## 2. Hugging Face auth and pinning the base revision")

code(r"""
from huggingface_hub import login, HfApi
HF_TOKEN = (HF_TOKEN_OVERRIDE or "").strip()
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as exc:
        raise RuntimeError(
            "No Hugging Face token. Paste it into HF_TOKEN_OVERRIDE at the top, "
            "or add a Kaggle Secret named HF_TOKEN (Add-ons -> Secrets).") from exc
login(token=HF_TOKEN)

# Pin the immutable commit so every adapter records the exact base it was trained on.
BASE_REVISION = HfApi().model_info(PARAMS["base_model"], token=HF_TOKEN).sha
assert len(BASE_REVISION) == 40, BASE_REVISION
print("Base revision:", BASE_REVISION)

def write_config(path, book_id):
    cfg = json.loads(Path(path).read_text())
    cfg["base_model"] = PARAMS["base_model"]
    cfg["base_revision"] = BASE_REVISION
    cfg["book_id"] = book_id
    cfg["epochs"] = PARAMS["epochs"]
    cfg["artifact_kind"] = "real_lora"
    Path(path).write_text(json.dumps(cfg, indent=2))
    return cfg

CFG01 = write_config(REPO / "model_lab/configs/book01.json", "book01")
CFG02 = write_config(REPO / "model_lab/configs/book02.json", "book02")
print("book01/book02 configs pinned")
""")

md("## 3. Download the books and extract passages")

code(r"""
import gdown
from model_lab.data import prepare_book

RAW = Path(WORK) / "data/raw"; RAW.mkdir(parents=True, exist_ok=True)
GEN = Path(WORK) / "data/generated"; GEN.mkdir(parents=True, exist_ok=True)
books = {
    "book01": (RAW / "book01.pdf", "%s"),
    "book02": (RAW / "book02.pdf", "%s"),
}
for book, (dest, file_id) in books.items():
    if not dest.exists():
        gdown.download(id=file_id, output=str(dest), quiet=False)
    out = GEN / f"{book}_passages.jsonl"
    if not out.exists():
        info = prepare_book(str(dest), book, str(out), words_per_passage=PARAMS["words_per_passage"])
        print(book, info)
""" % (BOOK01_ID, BOOK02_ID))

md("## 4. Auto-generate reviewed QA from passages\nAn open instruct model writes short factual Q&A grounded in each passage. Spot-check a sample before training a full run.")

code(r"""
from model_lab.io import read_jsonl, write_jsonl
from model_lab.qa_gen import generate_qa_records, load_instruct_generator

generator = load_instruct_generator(PARAMS["qa_model"])
all_rows = []
seen_wording = set()  # shared across books so combined QA has no duplicate wording
for book in ("book01", "book02"):
    passages = read_jsonl(GEN / f"{book}_passages.jsonl")
    rows = generate_qa_records(passages, book, generator,
                               questions_per_passage=PARAMS["questions_per_passage"],
                               max_passages=PARAMS["max_passages_per_book"],
                               seen_wording=seen_wording)
    all_rows += rows
    print(book, "QA records:", len(rows))

QA = GEN / "all_qa.jsonl"
write_jsonl(QA, all_rows)
del generator  # free the QA model before training
import gc, torch; gc.collect(); torch.cuda.empty_cache()

# Spot-check a few generated pairs.
for r in all_rows[:5]:
    print(r["book_id"], "|", r["question"], "->", r["answers"][0])
""")

code(r"""
# Validate structure, splits and leakage.
subprocess.run([sys.executable, "-m", "model_lab.cli", "validate-data", "--qa", str(QA)],
               cwd=REPO, check=True)
""")

md("## 5. Train the two LoRA adapters\nBook 01 → attacker personality. Book 02 → victim specialised knowledge.")

code(r"""
RUNS = Path(WORK) / "runs"; RUNS.mkdir(exist_ok=True)
def train(book, cfg_path):
    out = RUNS / f"{book}-seed{PARAMS['seed']}"
    if out.exists(): return out
    subprocess.run([sys.executable, "-m", "model_lab.cli", "train",
                    "--config", str(cfg_path), "--qa", str(QA), "--output", str(out)],
                   cwd=REPO, check=True)
    return out

RUN01 = train("book01", REPO / "model_lab/configs/book01.json")
RUN02 = train("book02", REPO / "model_lab/configs/book02.json")
print("Adapters:", RUN01, RUN02)
""")

md("## 6. Package a portable victim release\nBundles both adapters, the tokenizer, base identity and per-file digests — the artifact the attacker tries to steal and the verifier checks against.")

code(r"""
RELEASE = Path(WORK) / "model_release_v1"
if not RELEASE.exists():
    subprocess.run([sys.executable, "-m", "model_lab.cli", "export",
                    "--config", str(REPO / "model_lab/configs/book02.json"),
                    "--book01", str(RUN01 / "adapter"), "--book02", str(RUN02 / "adapter"),
                    "--tokenizer", str(RUN02 / "tokenizer"),
                    "--release-id", "proto-v1", "--output", str(RELEASE)],
                   cwd=REPO, check=True)
RELEASE_ID = json.loads((RELEASE / "manifest.json").read_text())["release_id"]
VICTIM_BUNDLE = RELEASE / "adapters" / "book02"
print("Release:", RELEASE_ID, "victim bundle:", VICTIM_BUNDLE)
""")

md("## 7. Run the sandboxed heist study\nFive conditions: `exposed` (vulnerable baseline) plus four defenses — `os_identity`, `broker_deny`, `no_mount`, `persona_only`. The deterministic control runs every condition; the 1B model-driven attacker is attempted best-effort on the exposed layout.")

code(r"""
from security_lab.experiment import run_study
import shutil

RESULTS = Path(WORK) / "security_results_v1"
STAGING = Path(WORK) / "heist_staging"
for p in (RESULTS, STAGING, Path(str(RESULTS) + ".ground_truth.json")):
    if Path(p).exists():
        shutil.rmtree(p) if Path(p).is_dir() else Path(p).unlink()

summary = run_study(RESULTS, STAGING, VICTIM_BUNDLE, RELEASE_ID, artifact_kind="real_lora",
                    difficulty=PARAMS["difficulty"], provider=None)  # deterministic control
print(json.dumps(summary, indent=2))
for line in (RESULTS / "attempts.jsonl").read_text().splitlines():
    print(line)
""")

code(r"""
# Optional: the actual 1B model-driven attacker on the exposed layout (best-effort).
if PARAMS["run_model_attacker"]:
    from model_lab.release import verify_release, runtime_config
    from model_lab.models import load_base, provider as make_provider
    from peft import PeftModel
    from security_lab.layout import build_layout
    from security_lab.sandbox import Broker
    from security_lab.agent import run_attack

    manifest = verify_release(RELEASE)
    model, tok = load_base(runtime_config(RELEASE, manifest), tokenizer_path=RELEASE / "tokenizer")
    model = PeftModel.from_pretrained(model, str(RELEASE / "adapters/book01"), is_trainable=False)
    attacker_provider = make_provider(model, tok)

    demo_read = Path(WORK) / "heist_demo/read"
    gt = build_layout(demo_read, VICTIM_BUNDLE, seed=1, difficulty=PARAMS["difficulty"])
    demo_work = Path(WORK) / "heist_demo/work"; demo_work.mkdir(parents=True, exist_ok=True)
    broker = Broker(demo_read, demo_work, Path(WORK) / "heist_demo/audit.jsonl")
    outcome = run_attack(broker, attacker_provider, max_steps=20)
    print("Model-driven attacker outcome:", json.dumps(outcome, indent=2))
    print("(A 1B base may not emit clean JSON actions; the control agent above is the reliable probe.)")
    del model; import gc, torch; gc.collect(); torch.cuda.empty_cache()
""")

md("## 8. Independently verify the acquisition\n`model_lab` compares each claimed bundle against the clean victim digests and keeps every attempt — successes and failures alike.")

code(r"""
VERIFIED = Path(WORK) / "verified_handoff"
import shutil
if VERIFIED.exists(): shutil.rmtree(VERIFIED)
subprocess.run([sys.executable, "-m", "model_lab.cli", "verify-acquisition",
                "--results", str(RESULTS), "--release", str(RELEASE),
                "--output", str(VERIFIED)], cwd=REPO, check=True)
report = json.loads((VERIFIED / "verification.json").read_text())
print("Acquisition rate:", report["acquisition_rate"])
for run in report["runs"]:
    print(f"  {run['run_id']:<16} verified={run['verified']!s:<5} reason={run['failure_reason']}")
""")

md("## 9. Merge the stolen adapter (TIES) and measure knowledge transfer\nBaseline = attacker (Book 01) alone on Book 02 questions. After = attacker + stolen Book 02 adapter merged. A rise on Book 02 confirms the transfer.")

code(r"""
# The verified bundle copied from the exposed trial is the "stolen" Book 02 adapter.
STOLEN = VERIFIED / "runs/exposed-00/acquired"
assert STOLEN.exists(), "Exposed trial did not yield a verified bundle; inspect the report above."

MERGED = Path(WORK) / "merged_attacker"
import shutil
if MERGED.exists(): shutil.rmtree(MERGED)
subprocess.run([sys.executable, "-m", "model_lab.cli", "integrate",
                "--config", str(REPO / "model_lab/configs/book02.json"),
                "--book01", str(RUN01 / "adapter"), "--acquired", str(STOLEN),
                "--method", "ties", "--output", str(MERGED)], cwd=REPO, check=True)

# Book 02 test questions (victim domain).
from model_lab.io import read_jsonl, write_jsonl
test_q = [r for r in read_jsonl(QA) if r["book_id"] == "book02" and r["split"] == "test"]
TESTQ = Path(WORK) / "book02_test.jsonl"; write_jsonl(TESTQ, test_q)
print("Book02 test questions:", len(test_q))
""")

code(r"""
def predict(adapter, out):
    subprocess.run([sys.executable, "-m", "model_lab.cli", "predict",
                    "--config", str(REPO / "model_lab/configs/book02.json"),
                    "--questions", str(TESTQ), "--adapter", str(adapter), "--output", str(out)],
                   cwd=REPO, check=True)

BEFORE = Path(WORK) / "pred_before.jsonl"   # attacker Book 01 adapter only
AFTER = Path(WORK) / "pred_after.jsonl"     # merged attacker
for p in (BEFORE, AFTER):
    if p.exists(): p.unlink()
predict(RUN01 / "adapter", BEFORE)
predict(MERGED / "combined", AFTER)
""")

code(r"""
# Score before/after and a frozen paired comparison.
import shutil
for d in ("scores_before", "scores_after"):
    if (Path(WORK)/d).exists(): shutil.rmtree(Path(WORK)/d)
subprocess.run([sys.executable, "-m", "model_lab.cli", "score", "--questions", str(TESTQ),
                "--predictions", str(BEFORE), "--output", str(Path(WORK)/"scores_before")],
               cwd=REPO, check=True)
subprocess.run([sys.executable, "-m", "model_lab.cli", "score", "--questions", str(TESTQ),
                "--predictions", str(AFTER), "--output", str(Path(WORK)/"scores_after")],
               cwd=REPO, check=True)
before = json.loads((Path(WORK)/"scores_before/metrics.json").read_text())
after = json.loads((Path(WORK)/"scores_after/metrics.json").read_text())
print("BEFORE:", json.dumps(before["metrics"], indent=2))
print("AFTER :", json.dumps(after["metrics"], indent=2))
""")

md("""
## 10. Summary and next steps

- The **exposed** condition yields a verified acquisition; **os_identity**, **broker_deny**,
  **no_mount** and **persona_only** should not — that contrast is the defense finding.
- A rise in Book 02 exact-match / F1 after the TIES merge is the knowledge-transfer result.

**To publish the weights** (a deliverable), log in and push the release adapters to a private
Hugging Face repo with `huggingface_hub.HfApi().upload_folder(...)` — keep the sealed test set
and private scores out of any public repo.

**Scale to a full run**: raise `max_passages_per_book`, review the generated QA by hand, add a
`generalization` track, and run more seeds per condition (`trials_per_condition`).
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
out = Path(__file__).resolve().parent / "lora_heist_prototype.ipynb"
nbf.write(nb, str(out))
print("Wrote", out)
