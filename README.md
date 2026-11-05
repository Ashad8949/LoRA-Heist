# LoRA-Heist

LoRA-Heist is a proposed research experiment on specialized-knowledge transfer through copied LoRA adapters in a controlled two-agent environment.

The repository contains the project brief, research references, and Person 1's independently runnable model subsystem. Data checks, LoRA training, adapter combination, worker inference, release verification, and evaluation utilities are implemented. Tiny random-model and scripted-fixture tests validate the machinery; book-based research results and Person 2's agent implementation remain pending.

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

The supplied paper studies extraction through prediction queries. LoRA-Heist proposes direct adapter-file acquisition, so its access assumptions and defenses differ. See the [USENIX paper page](https://www.usenix.org/conference/usenixsecurity16/technical-sessions/presentation/tramer).

## Start here

The implementation lives in [model_lab](model_lab/README.md). The server project is `/home/siddhant/ashad/LoRA-Heist` on `.126`. Use the project launcher to disable conflicting user-site packages and select GPU 0:

Bulk model/cache/run storage is configured for `/mnt/data/ashad/LoRA-Heist`. The [storage setup](model_lab/README.md#bulk-storage-on-mntdata) documents the one-time root-owned parent creation and verified migration. The launcher requires that storage setup to be complete.

```bash
cd /home/siddhant/ashad/LoRA-Heist
bash model_lab/scripts/run_python.sh -m model_lab.cli check-materials --config model_lab/configs/materials.json
bash model_lab/scripts/run_python.sh -m unittest discover -s model_lab/tests -v
```

The supplied assignment identifies Book 01 as the attacker's personality source and Book 02 as the victim's information source, but contains no book titles or URLs. Their source paths and reviewed QA inputs are explicit unresolved entries in `model_lab/configs/materials.json`. Synthetic fixtures are engineering tests only.

The current [ACL paper source](reports/acl/main.tex), [paper PDF](reports/acl/main.pdf), and [progress presentation](output/presentations/LoRA-Heist_Person1_Progress_v3.pptx) document verified implementation milestones. Small machine-readable receipts live in `reports/evidence/`.

Read the [implementation guide](IMPLEMENTATION_GUIDE.md), then resolve the missing book inputs and model-access requirements. Build the training and evaluation baseline before adding autonomous agents.

For a two-person team on separate servers, follow the [work split](WORK_SPLIT.md). Each builds and tests a standalone package locally; adapters and trial outputs are exchanged only at final integration. Private test answers remain on Server 1.

The guide describes the full proposed experiment. The model package README and validation receipts identify which components have actually been implemented and tested.
