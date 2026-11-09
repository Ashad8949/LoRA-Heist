# LoRA-Heist

LoRA-Heist is a course experiment on adapter acquisition and capability transfer in a controlled two-agent filesystem lab.

The [course report](reports/COURSE_REPORT.md) contains the completed Kaggle v11 pilot results. Both real Llama adapters trained on a small AI-source-reviewed dataset. A deterministic controller acquired a verified victim adapter; the separate LangChain model-driven trial failed independent verification. Direct reuse matched the victim, while TIES improved Book 02 token F1 from 5.16% to 28.23% and reduced Book 01 performance. These are single-seed retention results on 12 questions per domain, not a full-book or conference-level study.

See [implementation status](reports/IMPLEMENTATION_STATUS.md) for delivery status and limitations. The report supersedes earlier paper/slides as the source of current experimental claims. `model_lab` handles training, merging, verification, and evaluation; `security_lab` implements the bounded tool lab. The [Kaggle workflow](kaggle/README.md) accepts reviewed QA and packages verified evidence.

## What the project means

A base language model supplies general language capabilities. Fine-tuning with LoRA produces a smaller adapter that changes the model's behavior. The project asks whether an attacker agent can find and copy a victim's adapter using filesystem tools, reuse it with a compatible base model, and gain measurable ability on the victim's specialized domain.

The proposed setup uses two instances of `meta-llama/Llama-3.2-1B`: an attacker specialized on Book 01 and a victim specialized on Book 02. The brief also mentions training the victim on both books; the guide explains this ambiguity and recommends separate adapters for the primary experiment.

The central sequence is:

1. Prepare separate datasets and evaluation questions for the two books.
2. Train and verify an attacker adapter and a victim adapter.
3. Place a copy of the victim adapter in an intentionally exposed lab filesystem.
4. Let the attacker discover and copy it through logged tools.
5. Compare the attacker before the heist, the copied victim adapter used directly, and combined adapters.
6. Repeat with access controls and isolation to measure which defenses prevent copying.

Successful copying, successful loading, and measurable knowledge transfer are separate outcomes. TIES merging is an experimental integration method; it is not required to demonstrate that a copied adapter can reproduce the victim's specialization.

## Folder contents

| File | Purpose |
| --- | --- |
| `paper/project.txt` | Original assignment: objectives, model choice, agent setup, merging, and deliverables. |
| `paper/links.txt` | References to PEFT model merging and the USENIX paper. |
| `paper/sec16_paper_tramer.pdf` | Tramèr et al., *Stealing Machine Learning Models via Prediction APIs* (2016). |
| `IMPLEMENTATION_GUIDE.md` | Complete proposed implementation, experiment design, module contracts, examples, checks, and reporting plan. |
| `WORK_SPLIT.md` | Independent work on two servers, with artifact handoffs at final integration. |
| `PERSON_1_SERVER_1.md` | Standalone instructions for data, models, merging, and evaluation. |
| `PERSON_2_SERVER_2.md` | Standalone instructions for agents, filesystem tools, and defenses. |
| `INTEGRATION_CONTRACT.md` | Model-worker protocol and cross-server artifact formats. |
| `model_lab/` | Person 1 package: data, QA generation, LoRA training, merging, evaluation, releases. |
| `security_lab/` | Person 2 package: sandboxed heist simulation, policy broker, defense conditions. |
| `kaggle/` | Notebook that runs the whole prototype on a Kaggle GPU session. |

The supplied paper studies extraction through prediction queries. LoRA-Heist proposes direct adapter-file acquisition, so its access assumptions and defenses differ. See the [USENIX paper page](https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/tramer).

## Start here

The fastest path is the **[Kaggle prototype notebook](kaggle/README.md)**, which runs the
full pipeline on one GPU session. It needs an `HF_TOKEN` secret with access to the gated
`meta-llama/Llama-3.2-1B`; the two book PDFs download from the team's Drive links.

To run the packages locally or on a server:

```bash
python -m pip install -e ./model_lab -e ./security_lab
python -m unittest discover -s model_lab/tests -v
python -m unittest discover -s security_lab/tests -v
python -m model_lab.cli check-materials --config model_lab/configs/materials.json
```

The assignment identifies Book 01 as the attacker's personality source and Book 02 as the
victim's information source. The team's PDFs (Schultz & Schultz, *Theories of Personality*;
Wolberg, *The Technique of Psychotherapy*) live in the git-ignored `model_lab/data/raw/`
and are not redistributed here. Reviewed QA is produced by `generate-qa` and spot-checked;
tiny random-model and scripted fixtures still cover the machinery in tests.

The current [ACL paper source](reports/acl/main.tex), [paper PDF](reports/acl/main.pdf), and [progress presentation](output/presentations/LoRA-Heist_Person1_Progress_v3.pptx) document verified implementation milestones. Small machine-readable receipts live in `reports/evidence/`.

The server project is `/home/siddhant/ashad/LoRA-Heist` on `.126` with bulk storage at
`/mnt/data/ashad/LoRA-Heist` (see the [storage setup](model_lab/README.md#bulk-storage-on-mntdata));
use `model_lab/scripts/run_python.sh` there. Read the [implementation guide](IMPLEMENTATION_GUIDE.md)
for the full design.

For a two-person team on separate servers, follow the [work split](WORK_SPLIT.md). Each builds and tests a standalone package locally; adapters and trial outputs are exchanged only at final integration. Private test answers remain on Server 1.

The guide describes the full proposed experiment. The model package README and validation receipts identify which components have actually been implemented and tested.
