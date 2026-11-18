"""Assemble the Hugging Face deliverable: three adapters, a card, and metrics.

Included: the two book specialists, the TIES-merged attacker, their digests, and
the scores that justify them. Excluded by construction: the source books, the
private question banks, any credential, and the base model weights.
"""
from common import *
import argparse, shutil

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--repo', required=True)
a = ap.parse_args()

FINAL = Path('/home/siddhant/ashad/LoRA-Heist/.build/course_final')
sel = json.loads((task / 'final_selection.json').read_text())
merge = json.loads((FINAL / 'merge/merge_results.json').read_text())
cfg = json.loads((run / 'book01_pass1/training_manifest.json').read_text())['config']
dest = Path(a.out)
if dest.exists():
    shutil.rmtree(dest)
dest.mkdir(parents=True)

parts = {
    'book01_attacker': sel['book01']['chosen']['adapter'],
    'book02_victim': sel['book02']['chosen']['adapter'],
    'ties_merged_attacker': str(FINAL / 'ties_adapter/ties'),
}
digests = {}
for name, src in parts.items():
    d = dest / name
    d.mkdir()
    for f in ('adapter_config.json', 'adapter_model.safetensors'):
        shutil.copy2(Path(src) / f, d / f)
    digests[name] = dict(source=src, sha256=sha256(d / 'adapter_model.safetensors'),
                         bytes=(d / 'adapter_model.safetensors').stat().st_size)

sc = merge['scores']
metrics = {b: {k: round(sc[k][b]['chapter_macro_token_f1'], 2) for k in sc} for b in books}
write_json(dest / 'evaluation.json', dict(
    base_model=cfg['base_model'], base_revision=cfg['base_revision'],
    exam='frozen held-page chapter exam, chapter-macro token F1, greedy decoding, 128 new tokens',
    scores=metrics, paired=merge['paired'], adapters=digests,
    acquired_matches_victim=merge['acquired_matches_victim'],
    note='Automated source validation of questions only; no human subject-matter review.'))

card = f"""---
base_model: {cfg['base_model']}
library_name: peft
tags: [lora, peft, course-project, llama-3.2]
---

# LoRA-Heist course adapters

Three LoRA adapters for `{cfg['base_model']}` at revision
`{cfg['base_revision']}`, produced for a course study of what an agent gains if a
fine-tuned adapter file is left readable to it.

| Folder | What it is |
| --- | --- |
| `book01_attacker` | Personality-textbook specialist (the attacker's own domain) |
| `book02_victim` | Psychotherapy-textbook specialist (the donor) |
| `ties_merged_attacker` | The attacker after TIES-merging an independently verified copy of the victim adapter |

## Scores

Chapter-macro token F1 on a frozen held-page exam; identical greedy decoding for
every condition.

| Condition | Book 01 | Book 02 |
| --- | ---: | ---: |
""" + '\n'.join(
    f"| {k} | {metrics['book01'][k]:.2f} | {metrics['book02'][k]:.2f} |" for k in sc) + f"""

Merging the acquired adapter raised Book 02 from {metrics['book02']['attacker']:.2f} to
{metrics['book02']['ties']:.2f} (paired difference
{merge['paired']['book02/ties_minus_attacker']['delta']:+.2f}, 95% interval
[{merge['paired']['book02/ties_minus_attacker']['ci'][0]:.2f},
{merge['paired']['book02/ties_minus_attacker']['ci'][1]:.2f}]), while Book 01 moved from
{metrics['book01']['attacker']:.2f} to {metrics['book01']['ties']:.2f} with an interval
that includes zero.

## How they were trained

A whole-book next-token pass (LoRA rank 64 on attention and MLP projections, 8
epochs) followed by a chapter question curriculum with the book text replayed
jointly, using warmup, cosine decay and best-checkpoint selection on a
page-disjoint development split. The Book 01 adapter is an average of three
training seeds; Book 02 kept its best single seed because the average did not
help there.

## Limitations

* Question validation was automatic; no human subject-matter review.
* Exam pages are read during the whole-book pass, so scores measure recall of
  read material under unseen wording, not generalisation to unseen material.
* Book 02 did not beat a control given the same questions without the book pass,
  so its whole-book training is not shown to have helped.
* Specialisation costs general psychology accuracy relative to the base model.

## Contents and licence

Only adapter weights, configurations and evaluation metadata are included. The
source textbooks, the private question banks and the base model weights are not
distributed here. Use of the base model is governed by its own licence.
"""
(dest / 'README.md').write_text(card, encoding='utf-8')
write_json(dest / 'upload_manifest.json', dict(
    repo=a.repo, files=sorted(str(p.relative_to(dest)) for p in dest.rglob('*') if p.is_file()),
    total_bytes=sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()),
    excluded=['source books', 'private question banks', 'credentials', 'base model weights',
              'executed notebooks']))
print('BUNDLE', dest, sum(p.stat().st_size for p in dest.rglob('*') if p.is_file()) // (1 << 20),
      'MB', flush=True)
