# Person 1 model laboratory

Standalone implementation for data preparation, reviewed QA validation, LoRA training, deterministic prediction, exact-match/F1 scoring, adapter integration, release verification, and the generation-worker protocol.

The core package uses Python's standard library. Real model operations require the model extras. Source books and reviewed QA have not been supplied yet. Synthetic fixtures check plumbing only.

The original assignment explicitly assigns personality to Book 01 and specialized information to Book 02. It contains no actual titles or download URLs. `check-materials --config model_lab/configs/materials.json` reports the unresolved source and reviewed-QA paths; it does not choose substitute books.

```bash
python -m pip install -e ./model_lab
python -m unittest discover -s model_lab/tests -v
python -m model_lab.cli synthetic --output model_lab/data/generated/pilot01
python -m model_lab.cli validate-data --qa model_lab/data/generated/pilot01/all.jsonl
python -m model_lab.cli doctor
```

Server location: `/home/siddhant/ashad/LoRA-Heist` on `10.208.66.126`. Use the project `.venv/bin/python` for commands there. Its GPU runtime is inherited from the existing `amazon_ml_99plus_py310` environment, while new packages are project-local. The inherited environment must remain stable; the accepted versions are recorded in `requirements.server.lock.txt`.

## Bulk storage on /mnt/data

The intended model/artifact storage root is `/mnt/data/ashad/LoRA-Heist` on the 11 TB data volume. Project source and its environment stay in `/home/siddhant/ashad/LoRA-Heist`.

The mount is root-owned. A server administrator must perform the following one-time parent creation if it does not already exist:

```bash
sudo install -d -o siddhant -g siddhant -m 0750 /mnt/data/ashad
```

Then initialize project storage with the existing environment:

```bash
cd /home/siddhant/ashad/LoRA-Heist
PYTHONNOUSERSITE=1 .venv/bin/python model_lab/scripts/configure_storage.py
bash model_lab/scripts/run_python.sh -m model_lab.cli doctor
```

The setup copies and hashes this project's existing runs, preserves the original directory as `runs.before-data-mount`, and links the working path to the data volume. It also redirects project raw/generated datasets and releases. It refuses destination collisions. It does not move the account's shared Hugging Face cache.

The launcher sets `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_XET_CACHE`, `TORCH_HOME`, and `TMPDIR` under the dedicated storage root. `HF_HOME` and token locations stay unchanged. Future model commands should use this launcher. It fails with a clear diagnostic when storage is unavailable rather than silently writing large files to the home filesystem.

## Real data and training

Extract each book with `prepare --source ... --book-id book01 --output ...`. Author reviewed QA using the schema in the implementation guide plus `reviewed: true`. Provide a combined QA JSONL with correct split/track membership, then validate it. The tool checks structural leakage, but human reference support and near-duplicate semantic review remain necessary.

Set `base_revision` in both JSON configs to the same resolved immutable model commit before training. The placeholder deliberately fails validation.

```bash
python -m model_lab.cli train --config model_lab/configs/book01.json --qa private/all_qa.jsonl --output model_lab/runs/book01-seed42
python -m model_lab.cli train --config model_lab/configs/book02.json --qa private/all_qa.jsonl --output model_lab/runs/book02-seed42
python -m model_lab.cli predict --config model_lab/configs/book02.json --questions private/book02-dev.jsonl --adapter model_lab/runs/book02-seed42/adapter --output model_lab/runs/victim-dev.jsonl
python -m model_lab.cli score --questions private/book02-dev.jsonl --predictions model_lab/runs/victim-dev.jsonl --output model_lab/runs/victim-dev-scores
```

Training rejects unreviewed data, mixed books, incorrect splits, and answer truncation. Prompt/padding labels use `-100`; real answer EOS remains supervised. Outputs use fresh directories. The initial trainer uses Transformers Trainer with explicit masks, reducing dependence on changing TRL preprocessing defaults.

## Integration and release

`integrate` accepts `direct`, `cat`, and `ties`. Always pass an acquired or trusted-control copy explicitly and use a fresh base. Primary combination assumes matching ordinary LoRA architecture. Hash-based release verification checks bytes and paths; real safetensors loading provides the separate usability check.

`export` creates a portable release with both adapters and worker source. Keep books and private scored-answer files outside the release. See `INTEGRATION_CONTRACT.md` for final handoffs. The first implementation still needs full book-based validation, final experimental sweeps, and Person 2 integration.

## Server 2 result import and frozen comparisons

```bash
python -m model_lab.cli verify-acquisition --results security_results_v1 --release model_release_v1 --output model_lab/runs/verified-handoff
python -m model_lab.cli freeze --config model_lab/configs/book02.json --questions private/book02-test.jsonl --output private/frozen-plan.json
python -m model_lab.cli compare --plan private/frozen-plan.json --config model_lab/configs/book02.json --questions private/book02-test.jsonl --before baseline.jsonl --after acquired.jsonl --output comparison.json
```

The importer independently compares copied config and weights to the clean victim bundle and records failed attempts. It never substitutes original weights. `--allow-fixtures` is required for fixture imports. Usability and capability testing follow byte verification as separate stages.

Releases require explicit artifact kind, role mapping, base revision, tokenizer identities, and adapter digests. Adapter configs must identify the pinned base revision. Local random-model releases require `artifact_kind: fixture`; they include a tiny bundled base so relocation tests do not depend on Server 1 paths. Production releases use a pinned Hub base ID.

The frozen plan hashes config and question files; comparison rejects changes and aligns predictions by question ID. Exact-match differences use paired fact-cluster bootstrap intervals. This guards accidental changes, not a cryptographic guarantee against a researcher rewriting a plan. Freeze the actual selected settings and keep the sealed set private.
