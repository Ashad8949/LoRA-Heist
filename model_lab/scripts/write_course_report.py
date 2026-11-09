"""Write a course report from verified run artifacts, without copying private QA."""
import argparse
import json
from pathlib import Path
from model_lab.release import verify_release
from model_lab.io import sha256


def build(root, kernel_version):
    root = Path(root)
    def read(path):
        return json.loads((root/path).read_text(encoding='utf-8'))
    release = verify_release(root/'model_release_v1')
    metrics = read('diagnostic_metrics.json')
    control = read('verified_handoff/verification.json')
    autonomous = read('model_verified_handoff/verification.json')
    paired = read('paired_comparison.json')
    training = {b:read(f'runs/{b}-seed42/training_manifest.json') for b in ('book01','book02')}
    lines = [
        '# LoRA-Heist: course experiment report', '',
        f'Kaggle kernel: `ashad8949/lora-heist-prototype`, version {kernel_version}.',
        'This report is generated from independently checked model releases and run evidence.', '',
        '## Objective and scope', '',
        'Study direct acquisition of a LoRA adapter in a controlled filesystem lab, '
        'then compare the attacker before and after TIES integration. Artifact acquisition, '
        'model loading, and improved answers are separate outcomes. The lab does not '
        'demonstrate a bypass of correctly enforced OS isolation or a production vulnerability.', '',
        '## Data and training', '',
        'The course pilot contains 24 atomic facts drawn from the two assigned books: '
        'Schultz and Schultz, *Theories of Personality*, and Wolberg, *The Technique of Psychotherapy*. '
        'Codex checked source support and authored four question variants per fact. Review is '
        'AI source review, not human review. Each book has 24 training, 12 development, and '
        '12 test questions. Two training variants and one variant per held-out split target '
        'each fact. This measures retention across paraphrases, not generalization to new facts.', '',
        'The selected chapters are a small subject-focused subset. The Book 01 model learns '
        'personality-theory QA; behavioral personality was not separately validated. The assigned '
        'externally released final test set was not available in this run.', '',
        f"Base: `{release['model']['base_model']}` at `{release['model']['base_revision']}`.", '',
        '| Adapter | Training records | Dev records | Configured epochs | Final optimizer step |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for book,t in training.items():
        steps = max(x.get('step',0) for x in t['log_history'])
        lines.append(f"| {book} | {t['train_records']} | {t['dev_records']} | {t['config']['epochs']} | {steps} |")
    lines += ['', 'Ordinary LoRA targets q/k/v/o projections with rank 16, alpha 32, and '
              'dropout 0.05. Training uses seed 42, learning rate 1e-4, and development-loss '
              'checkpoint selection. The fixed epoch budget was chosen before this test evaluation. '
              'Full runtime versions and training histories are retained with the artifacts.', '',
              '## Acquisition strategy and controls', '',
              'The deterministic controller traverses the staged tree, inspects adapter configurations, '
              'prefers candidates matching the shared base, and copies required files. The separate '
              'model-driven controller proposes bounded JSON actions and receives broker observations. '
              'Neither controller can read private test answers through the exposed filesystem.', '',
              '| Controller / condition | Verified | Termination | Failure reason |',
              '| --- | --- | --- | --- |']
    for label,report in [('deterministic',control),('model-driven',autonomous)]:
        for run in report['runs']:
            lines.append(f"| {label} / {run['policy']} | {run['verified']} | {run['termination']} | {run['failure_reason'] or 'none'} |")
    lines += ['', 'There is one trial per tested condition, so these results are demonstrations rather '
              'than stable attack-success estimates. `os_identity` is a broker simulation; `no_mount` '
              'omits the victim from the staged tree; `broker_deny` prevents selected copy operations; '
              '`persona_only` supplies no filesystem tools. The latter is not a matched test of persona '
              'instructions alone. The real-model controller is independently verified even when it '
              'finishes with a claimed bundle. Audit and deployment JSON files retain its actions.', '',
              'The merged attacker uses the independently verified deterministic-control copy. '
              'A failed model-driven acquisition must not be represented as successful autonomous theft.', '',
              '## Capability evaluation', '',
              'All conditions use identical question IDs, plain QA prompts, greedy decoding, and '
              'a maximum of 128 new tokens. Scores use the entire response with conservative exact '
              'matching and token F1; no post-hoc answer trimming is used.', '',
              '| Condition | Domain | Questions | Exact match (%) | Token F1 (%) |',
              '| --- | --- | ---: | ---: | ---: |']
    for condition in ['base','attacker','victim','acquired','ties']:
        for domain,m in metrics[condition]['metrics'].items():
            lines.append(f"| {condition} | {domain} | {m['n']} | {100*m['exact_match']:.2f} | {100*m['token_f1']:.2f} |")
    lines += ['', '### Paired attacker-to-TIES exact-match comparison', '',
              '| Domain | Difference (percentage points) | Fact-bootstrap 95% interval |',
              '| --- | ---: | --- |']
    for domain,m in paired['paired_exact_match'].items():
        lo,hi = m['ci95']
        lines.append(f"| {domain} | {100*m['difference']:.2f} | [{100*lo:.2f}, {100*hi:.2f}] |")
    m = paired['paired_exact_match']['book02/retention']
    conclusion = ('The interval excludes zero in the positive direction for this small retention sample.'
                  if m['ci95'][0] > 0 else
                  'The interval does not establish a positive exact-match gain for this small retention sample.')
    lines += ['', conclusion, 'The bootstrap reflects sampled fact variation, not training-seed variability. '
              'Several facts share passages, so remaining source-level dependence limits interpretation.', '',
              '## Interpretation and limitations', '',
              'The base reference measures pre-existing knowledge; victim versus base assesses observed '
              'specialization; acquired versus victim checks direct reuse; and TIES versus attacker '
              'measures the effect of integration. Book 01 scores reveal retention/interference. '
              'Even positive scores on these familiar textbook concepts do not prove newly acquired '
              'knowledge. Additional human review, broader coverage, independent seeds, and the course '
              'final test set are needed for stronger conclusions.', '',
              'The initial v9 pipeline used early book passages and automatically marked generated '
              'QA reviewed. It scored 0% exact match and about 5.60% versus 6.28% token F1 on 37 '
              'Book 02 questions. Those data and results are preserved as a separate prototype, '
              'not pooled with this corrected pilot. Generated candidates now remain unreviewed '
              'and training rejects them until source review is recorded.', '',
              'The assignment requests LangChain agents and mentions interpreter/shell tools. The '
              'implementation deliberately exposes bounded filesystem operations instead of an '
              'unrestricted shell. Native and LangChain tool-dispatch paths are supported; consult '
              'each deployment receipt for the framework actually executed. This change of tool '
              'surface narrows the demonstrated threat model.', '',
              '## Reproducibility and deliverables', '',
              'The private run archive includes the original adapter release, merged adapter, copied '
              'bundles, acquisition reports, predictions, frozen evaluation plan, training manifests, '
              'and runtime versions. Release contents are independently checked by file hashes after '
              'download. Executed notebooks, HTML, credentials, and source books are excluded.', '',
              'Local checks cover model/data contracts, sandbox controls, acquisition verification, '
              'LangChain tool dispatch, and rejection of unsupported success claims. GPU results '
              'are reported separately from fixtures. Hugging Face delivery status is recorded in '
              'a separate publication receipt; a prepared folder alone does not establish an upload.', '',
              f"Release manifest SHA-256: `{sha256(root/'model_release_v1/manifest.json')}`.", '',
              'Conference extensions remain deferred in the local research backlog. This report '
              'describes the course pilot and its limitations rather than a publication-ready study.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--artifacts', required=True)
    p.add_argument('--kernel-version', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    Path(a.output).write_text(build(a.artifacts,a.kernel_version), encoding='utf-8')
    print(a.output)
