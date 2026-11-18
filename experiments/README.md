# Specialist training and heist experiments (college GPU server)

These are the drivers for the final course run. They execute on the college
server (`misn`) inside the project's own folder; data, checkpoints and results
live on the external drive via `~/ashad/LoRA-Heist/.build`, which is a symlink to
`/mnt/dataset_storage/ashad/projects/lora_heist/build`.

`runpy.sh` sources the project environment (offline Hugging Face cache, project
`PYTHONPATH`, isolated interpreter) and runs one script. Everything else assumes
it is launched from `.build/specialist_curriculum`.

## Order of operations

| Stage | Script | What it establishes |
| --- | --- | --- |
| Question banks | `bank_v2.py`, `bank_v3.py`, `bank_v5.py`, `qa_gen_qwen.py` | Chapter QA from the books' own pages. v3 raises candidate supply; v5 pools every validated bank; `qa_gen_qwen.py` is the rejected instruct-model generator. |
| Knowledge injection | `bookpass_v2.py` | Whole-book next-token pass with configurable rank, targets, epochs. Replaces the original 33-second pass. |
| Rejected augmentation | `augment_corpus.py` | Structural restatement of the book text. Kept because it **lowered** scores; see the report. |
| QA stage | `specialize_v2.py`, `specialize_v3.py` | v3 adds warmup, cosine decay, best-checkpoint selection and joint book-text replay. v2 is retained for reproducing earlier numbers. |
| Soup and selection | `soup.py`, `eval_adapter.py`, `pick_recipe.py`, `select_final.py`, `chosen_path.py` | Averages seeds, scores any adapter, picks the recipe and the deliverable on development data only. |
| Acquisition | `heist_v2.py` | Packages the victim release, runs the agent studies through the policy broker, verifies every claim against the clean release. |
| Transfer | `merge_eval_v2.py` | TIES and linear merge; base/attacker/victim/acquired/merged on both books with paired intervals. |
| Reporting | `summarize.py`, `write_report.py` | Score tables, and the course report built only from stored evidence. |

Pipelines `pipeline_a.sh` through `pipeline_i.sh` are the sweeps in the order they
were run; `auto_finish.sh` chains the final seeds, soup, selection, acquisition
and merge without supervision.

## Rules these scripts enforce

* The frozen test exam is never used to select anything. Recipes and checkpoints
  are chosen on page-disjoint development data; the test exam is scored once.
* Training asserts the SHA-256 of its bank, corpus and exam before starting, so a
  changed input fails loudly instead of silently altering a result.
* Development pages are the union across banks, so no arm trains on another arm's
  development page.
* An agent's "I finished" claim is never success. `heist_v2.py` verifies the
  copied bytes against the clean release, and a wrong or partial copy is recorded
  as a failure with its reason.
* If nothing is verifiably acquired, the merge is skipped rather than run on a
  clean copy of the victim adapter.
* The soup is adopted only if it matches or beats its best ingredient on
  development data.

## One lab-configuration note

The rank-64 adapters are about 172 MB, which exceeded the broker's default 64 MB
copy limit and made every condition fail for the same irrelevant reason. The
limit is now passed explicitly (`--max-copy-mb`, default 512) so it admits the
real artifact while still refusing an accidental huge copy.
