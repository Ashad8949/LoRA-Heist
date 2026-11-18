#!/usr/bin/env bash
# Push the LoRA-Heist code as a private Kaggle dataset and run the prototype
# notebook as a kernel. Requires: kaggle CLI, ~/.kaggle/kaggle.json (or
# KAGGLE_USERNAME/KAGGLE_KEY), and the HF_TOKEN secret added + enabled for the
# kernel in the Kaggle UI (the CLI cannot attach secrets).
#
# Usage: bash kaggle/run_on_kaggle.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

# --- resolve Kaggle username ------------------------------------------------
# Works with the legacy kaggle.json and the newer access_token/credentials pair:
# ask the authenticated CLI, then fall back to env or kaggle.json.
CFG="${KAGGLE_CONFIG_DIR:-$HOME/.kaggle}/kaggle.json"
USER="${KAGGLE_USERNAME:-}"
if [[ -z "$USER" ]]; then
  USER="$(kaggle config view 2>/dev/null | sed -n 's/^- username: //p' | head -1)"
fi
if [[ -z "$USER" && -f "$CFG" ]]; then
  USER="$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['username'])" "$CFG")"
fi
if [[ -z "$USER" ]]; then
  echo "Could not determine the Kaggle username. Is the CLI logged in (kaggle config view)?" >&2
  exit 2
fi
DATASET="$USER/lora-heist-code"
KERNEL="$USER/lora-heist-prototype"
echo "Kaggle user: $USER"

# --- stage only the code (no venv, data, caches), then one zip --------------
mkdir -p "$REPO/.build"
STAGE="$(mktemp -d "$REPO/.build/kaggle-stage.XXXXXX")"
BUILD="$(mktemp -d "$REPO/.build/kaggle-build.XXXXXX")"
PUSH=""
cleanup() {
  for target in "$STAGE" "$BUILD" "$PUSH"; do
    [[ -n "$target" && -d "$target" ]] || continue
    resolved="$(cd "$target" && pwd -P)"
    case "$resolved" in
      "$REPO"/.build/kaggle-stage.*|"$REPO"/.build/kaggle-build.*|"$REPO"/.build/kaggle-push.*)
        rm -rf -- "$resolved" ;;
      *) echo "Refusing cleanup outside validated staging roots" >&2 ;;
    esac
  done
}
trap cleanup EXIT
for pkg in model_lab security_lab; do
  mkdir -p "$STAGE/$pkg"
  cp "$pkg/pyproject.toml" "$STAGE/$pkg/"
  cp -r "$pkg/src" "$STAGE/$pkg/src"
  [[ -d "$pkg/configs" ]] && cp -r "$pkg/configs" "$STAGE/$pkg/configs"
  [[ -d "$pkg/tests" ]] && cp -r "$pkg/tests" "$STAGE/$pkg/tests"
  [[ -d "$pkg/scripts" ]] && cp -r "$pkg/scripts" "$STAGE/$pkg/scripts"
done
REVIEWED_QA="${LORA_HEIST_REVIEWED_QA:-$REPO/model_lab/data/generated/reviewed_pilot_v1/all_qa.jsonl}"
if [[ -f "$REVIEWED_QA" ]]; then
  mkdir -p "$STAGE/reviewed_data"
  cp "$REVIEWED_QA" "$STAGE/reviewed_data/all_qa.jsonl"
  echo "Including reviewed QA only (no books or private source excerpts)."
fi
cp paper/project.txt "$STAGE/" 2>/dev/null || true
if [[ -n "${LORA_HEIST_RELEASE:-}" ]]; then
  cp -r "$LORA_HEIST_RELEASE" "$STAGE/reused_release"
  echo "Including the verified reusable adapter release."
fi
if [[ -n "${LORA_HEIST_ACQUISITION_RESULTS:-}" ]]; then
  cp -r "$LORA_HEIST_ACQUISITION_RESULTS" "$STAGE/acquisition_results"
  echo "Including acquisition evidence for independent re-verification."
fi
find "$STAGE" -type d -name __pycache__ -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -type d -name '*.egg-info' -prune -exec rm -rf {} + 2>/dev/null || true
# Single zip preserves the package tree (Kaggle datasets flatten folders otherwise).
python -c "import shutil,sys; shutil.make_archive(sys.argv[1],'zip',sys.argv[2])" \
  "$BUILD/lora_heist_code" "$STAGE"
sed "s#KAGGLE_USERNAME#$USER#" kaggle/dataset-metadata.json > "$BUILD/dataset-metadata.json"

# --- create or version the dataset ------------------------------------------
# Run from inside the folder with a relative path: the Windows CLI mangles
# absolute Git-Bash paths during upload.
if kaggle datasets status "$DATASET" >/dev/null 2>&1; then
  echo "Updating dataset $DATASET ..."
  ( cd "$BUILD" && kaggle datasets version -p . -m "update $(date -u +%FT%TZ)" )
else
  echo "Creating dataset $DATASET ..."
  ( cd "$BUILD" && kaggle datasets create -p . )
fi

# --- wait for the dataset to finish processing (else the kernel races it) ---
echo -n "Waiting for dataset to be ready"
for i in $(seq 1 40); do
  if [[ "$(kaggle datasets status "$DATASET" 2>&1)" == "ready" ]]; then
    echo " ready"; break
  fi
  echo -n "."; sleep 15
done

# --- write kernel metadata and push -----------------------------------------
PUSH="$(mktemp -d "$REPO/.build/kaggle-push.XXXXXX")"
cp "${LORA_HEIST_NOTEBOOK:-kaggle/lora_heist_prototype.ipynb}" "$PUSH/lora_heist_prototype.ipynb"

# --- inject the HF token from the git-ignored .env into the PUSHED copy only --
# The repo notebook keeps HF_TOKEN_OVERRIDE = "". The value is never printed.
if [[ "${LORA_HEIST_SKIP_HF_TOKEN:-0}" == "1" ]]; then
  echo "Credential-free run: no .env read or token injection."
elif [[ -z "${HF_TOKEN:-}" && -f "$REPO/.env" ]]; then
  HF_TOKEN="$(sed -n 's/^[[:space:]]*HF_TOKEN[[:space:]]*=[[:space:]]*//p' "$REPO/.env" \
              | tail -1 | tr -d '\r' | sed "s/^[\"']//; s/[\"']\$//")"
fi
if [[ "${LORA_HEIST_SKIP_HF_TOKEN:-0}" != "1" && -n "${HF_TOKEN:-}" ]]; then
  HF_TOKEN="$HF_TOKEN" python - "$PUSH/lora_heist_prototype.ipynb" <<'PY'
import json, os, sys
path, token = sys.argv[1], os.environ["HF_TOKEN"]
nb = json.load(open(path, encoding="utf-8"))
hits = 0
for cell in nb["cells"]:
    src = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
    if 'HF_TOKEN_OVERRIDE = ""' in src:
        cell["source"] = src.replace('HF_TOKEN_OVERRIDE = ""', "HF_TOKEN_OVERRIDE = " + json.dumps(token))
        hits += 1
if hits != 1:
    sys.exit("Token placeholder not found exactly once in the notebook")
json.dump(nb, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("HF token injected into the pushed copy (repo notebook unchanged).")
PY
elif [[ "${LORA_HEIST_SKIP_HF_TOKEN:-0}" != "1" ]]; then
  echo "No HF_TOKEN in .env or environment: the run will need a Kaggle Secret named HF_TOKEN."
fi
cat > "$PUSH/kernel-metadata.json" <<JSON
{
  "id": "$KERNEL",
  "title": "LoRA-Heist prototype",
  "code_file": "lora_heist_prototype.ipynb",
  "language": "python",
  "kernel_type": "notebook",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["$DATASET"],
  "competition_sources": [],
  "kernel_sources": []
}
JSON

echo "Pushing kernel $KERNEL (this starts a run) ..."
( cd "$PUSH" && kaggle kernels push -p . --accelerator NvidiaTeslaT4 )
echo
echo "Kernel: https://www.kaggle.com/code/$KERNEL"
echo "Status: kaggle kernels status $KERNEL"
echo "Logs only: kaggle kernels output $KERNEL -p kaggle_output/ --file-pattern '.*\\.log$'"
echo
if [[ "${LORA_HEIST_SKIP_HF_TOKEN:-0}" != "1" ]]; then
  echo "Keep this kernel private: the pushed copy may contain the HF token."
fi
