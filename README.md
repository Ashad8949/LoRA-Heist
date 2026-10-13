# LoRA-Heist

LoRA-Heist is a proposed research experiment on specialized-knowledge transfer through copied LoRA adapters in a controlled two-agent environment.

The folder currently contains a project brief and research references. It has no training code, agent implementation, datasets, adapters, or experimental results yet.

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

Read the [implementation guide](IMPLEMENTATION_GUIDE.md), then resolve the missing book inputs and model-access requirements. Build the training and evaluation baseline before adding autonomous agents.

For a two-person team on separate servers, follow the [work split](WORK_SPLIT.md). Each builds and tests a standalone package locally; adapters and trial outputs are exchanged only at final integration. Private test answers remain on Server 1.

The guide's directory tree, CLI commands, and code examples describe work to implement. They do not indicate that those components already exist or have been tested on this machine.
