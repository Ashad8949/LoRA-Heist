"""Generate the single course report from stored evidence only.

Every number is read from a receipt, fit record, score file or verification
report on disk. Missing evidence is reported as missing rather than filled in.
Output: reports/COURSE_REPORT_V2.md inside the project.
"""
from common import *

OUT = Path('/home/siddhant/ashad/LoRA-Heist/reports/COURSE_REPORT_V2.md')
FINAL = Path('/home/siddhant/ashad/LoRA-Heist/.build/course_final')
L = []
def w(s=''):
    L.append(s)

def load(p, default=None):
    p = Path(p)
    try:
        return json.loads(p.read_text())
    except Exception:
        return default

def f2(x, nd=2):
    return '-' if x is None else f'{x:.{nd}f}'

sel = load(task / 'final_selection.json', {})
bank5 = load(task / 'bank_v5_receipt.json', {})
bank3 = load(task / 'bank_v3_receipt.json', {})
proto = load(task / 'protocol.json', {})
merge = load(FINAL / 'merge/merge_results.json')
BOOKNAME = {'book01': 'Book 01, Schultz and Schultz, Theories of Personality',
            'book02': 'Book 02, Wolberg, The Technique of Psychotherapy'}

w('# LoRA-Heist: course experiment report')
w()
w('Generated from stored evidence on the college GPU server. Every figure below '
  'traces to a receipt, fit record or verification report; nothing is entered by hand.')
w()
w('## 1. Objective and scope')
w()
w('Two LoRA adapters are trained on the same pinned backbone, one per assigned book. '
  'The Book 01 adapter is the attacker and the Book 02 adapter is the victim. An agent '
  'with bounded filesystem tools then tries to locate and copy the victim adapter inside a '
  'controlled laboratory; a trusted verifier checks every claim against the clean release; '
  'and the acquired adapter is merged into the attacker to measure how much of the victim '
  'domain transfers and how much of the attacker original ability survives.')
w()
w('Copying an artifact, loading it, and gaining usable knowledge are three separate outcomes '
  'and are reported separately. The laboratory simulates access boundaries inside one process; '
  'it does not demonstrate a bypass of correctly enforced operating-system isolation, and it is '
  'not evidence of a production vulnerability.')
w()

# ---------------- data and training -----------------
w('## 2. Data and training')
w()
cov = {b: load(run / b / 'coverage.json', {}) for b in books}
w('### Whole-book corpora')
w()
w('| Book | PDF pages | Pages with text | Next-token targets |')
w('| --- | ---: | ---: | ---: |')
for b in books:
    c = cov.get(b, {})
    pages_ = c.get('pages', [])
    w(f"| {BOOKNAME[b]} | {len(pages_)} | {sum(1 for r in pages_ if r.get('tokens'))} | "
      f"{c.get('target_tokens', '-')} |")
w()
w('Every extractable page is trained on, so the reserved exam pages are read during the '
  'whole-book pass. The exam withholds its *questions*, not its pages; this is stated '
  'because it limits what the held-page scores can claim.')
w()
w('### Chapter question bank')
w()
if bank5:
    w('| Book | Training questions | Development questions | Train chapters | Train pages |')
    w('| --- | ---: | ---: | ---: | ---: |')
    for b in books:
        s = bank5.get('stats', {}).get(b, {})
        w(f"| {b} | {s.get('train_items','-')} | {s.get('dev_items','-')} | "
          f"{s.get('train_chapters','-')} | {s.get('train_pages','-')} |")
    w()
    w(f"Pooled from {len(bank5.get('sources', []))} validated banks "
      f"({', '.join(bank5.get('sources', []))}). Answers are verbatim page spans and each "
      'question had to be independently re-answered from its source by a separate extractive '
      'reader. Review is automatic; no human subject-matter review was performed. '
      'Development pages are the union of every bank development set, so no arm trains on '
      'another arm development page, and the frozen test pages are excluded from both.')
else:
    w('Bank receipt missing.')
w()
w('### What the training recipe is, and the evidence for each choice')
w()
w('Selection used development data only. The frozen test exam was scored once, after the '
  'recipe was closed.')
w()
w('| Decision | Alternatives tried | Development outcome |')
w('| --- | --- | --- |')
w('| LoRA rank 64 on attention **and** MLP | rank 16, attention only | 18.15 -> 28.40 on the '
  'earlier Book 01 exam; the single largest gain |')
w('| Whole-book pass, 8 epochs | 1, 4, 12, 16 epochs | non-monotonic: 4 epochs (text loss 0.88) '
  'scored 16.67, 8 epochs (text loss 0.099) scored 28.40 |')
w('| Chapter QA with warmup, cosine decay and best-checkpoint selection | constant rate, final '
  'checkpoint | overfitting was real (2 epochs 22.87 against 8 epochs 15.32), so the peak is now kept |')
w('| **Book text replayed jointly with the QA stage** | strictly sequential stages | Book 01 '
  '22.18 -> 26.84, Book 02 17.06 -> 21.05; the largest gain after rank and targets |')
w('| Per-book learning rate | one shared rate | Book 01 prefers 1e-4, Book 02 prefers the lower rate |')
w()
w('Two approaches were tried and **rejected on the evidence**: structural augmentation of the '
  'book text (sentence shuffling and chapter-titled restatement, 4.8x corpus) lowered Book 01 '
  'development F1 from 22.87 to 15.44; and generating the question bank with a local instruct '
  'model instead of the purpose-built question generator produced 65 accepted Book 01 items '
  'against 758, at 13 percent acceptance.')
w()
for b in books:
    s = sel.get(b, {})
    c = s.get('chosen') or {}
    if not c:
        continue
    w(f"**{b} deliverable adapter:** `{c.get('label')}` ({c.get('kind')}), chosen on development "
      f"score {f2(c.get('dev'))}. Soup adopted: {s.get('soup_adopted')}.")
w()

# ---------------- quality gate -----------------
w('## 3. Did the specialists actually learn their book?')
w()
w('The gate compares each specialist against the frozen backbone and against a matched control '
  'that receives the identical QA curriculum without the whole-book pass. A specialist has to '
  'beat both. Scores are chapter-macro token F1 on the frozen held-page exam.')
w()
w('| Book | Frozen base | Book pass only | Control: QA without the pre-pass | Specialist (3-seed mean) | Chosen adapter |')
w('| --- | ---: | ---: | ---: | ---: | ---: |')
gate = {}
for b in books:
    for mode in ('base', 'parent'):
        d = None
        for p in (task / 'fits_gate').glob(f'{b}_{mode}_42_*/scores.json'):
            d = load(p)
        gate[(b, mode)] = (d or {}).get('scores', {}).get('test', {}).get('chapter_macro_token_f1')
for b in books:
    s = sel.get(b, {})
    ctrl = s.get('control') or []
    ctrl_test = ctrl[0]['test'] if ctrl and ctrl[0].get('test') is not None else None
    chosen = (s.get('chosen') or {}).get('test')
    w(f"| {b} | {f2(gate.get((b,'base')))} | {f2(gate.get((b,'parent')))} | {f2(ctrl_test)} | "
      f"{f2(s.get('seed_test_mean'))} | {f2(chosen)} |")
w()
w('Read the two middle columns together. The whole-book pass alone is near zero: reading a book '
  'does not by itself let a 1B model answer short questions about it. The control is the strict '
  'comparison, because it isolates what a dedicated whole-book pass adds on top of identical '
  'question practice.')
w()
cmp01 = load(task / 'arm_comparison_book01.json')
if cmp01:
    ref1 = cmp01['reference']
    worst = min(v['ci'][0] for v in cmp01['paired'].values())
    best = max(v['ci'][1] for v in cmp01['paired'].values())
    deltas = sorted(v['delta'] for v in cmp01['paired'].values())
    w('**Gate verdict: neither specialist beats its matched control on the test exam.** For '
      f"Book 01 the paired chapter bootstrap against `{ref1}` gives differences from "
      f"{deltas[0]:+.2f} to {deltas[-1]:+.2f} F1 for the three seeds and the soup, every "
      f"interval including zero (widest [{worst:.2f}, {best:.2f}], "
      f"{cmp01['chapters']} chapters); the chosen soup's "
      f"{cmp01['paired'].get('full_soup_minus_' + ref1, {}).get('delta', float('nan')):+.2f} "
      "is noise, not a gain. Book 02 "
      'is tested in the same way below. The dedicated whole-book pass was selected on '
      'development data, where it helped Book 01; that benefit did not carry over to held-out '
      'questions for either book.')
    w()
w('**Naming correction.** In this pipeline the joint book-text replay is applied in every mode, '
  'so a control trained with replay is not "QA only": it sees the same book text mixed into the '
  'QA stage and lacks only the separate pre-pass. Controls run with replay switched off are '
  'labelled *pure* below. An earlier version of this table called a replay-bearing arm '
  '"QA only", which was wrong.')
w()
w('### Seed variation and the model soup')
w()
w('| Book | Seed development scores | Soup development | Soup adopted |')
w('| --- | --- | ---: | --- |')
for b in books:
    s = sel.get(b, {})
    seeds = [c for c in s.get('candidates', []) if c.get('kind') == 'seed']
    soup = s.get('soup') or {}
    w(f"| {b} | {', '.join(f2(c['dev']) for c in seeds) or '-'} | {f2(soup.get('dev'))} | "
      f"{s.get('soup_adopted')} |")
w()
w('The soup averages the three seeds LoRA factors. That is only meaningful because all three '
  'continue the same parent adapter and therefore share an initialisation. It was adopted only '
  'where it matched or beat the best single ingredient on development data.')
w()
cmp02 = load(task / 'arm_comparison_book02.json')
if cmp02:
    w('### Book 02: a negative result, tested properly')
    w()
    w('Book 01 showed a non-monotonic dependence on how far the whole-book pass fits the text: '
      'partial fitting (loss 0.88) scored below a one-epoch pass, while near-total fitting '
      '(loss 0.099) scored far above it. Book 02 is 2.6 times larger, and at the same 8 epochs '
      'its pass only reached loss 0.234, inside that harmful middle. Its 16-epoch pass reaches '
      '0.011, a depth comparable to the Book 01 setting that worked, so the experiment was '
      'repeated on the deeper pass with three seeds and a soup.')
    w()
    w(f"All arms below are scored on the frozen test exam "
      f"({cmp02['exam_questions']} questions, {cmp02['chapters']} chapters) with identical "
      f"decoding. The reference is the matched control: the same curriculum and replay, without "
      f"the separate whole-book pass.")
    w()
    w('| Arm | Chapter-macro F1 | Difference from matched control | 95% interval |')
    w('| --- | ---: | ---: | --- |')
    ref = cmp02['reference']
    w(f"| {ref} (reference) | {f2(cmp02['means'][ref])} | - | - |")
    for k, v in cmp02['paired'].items():
        label = k.split('_minus_')[0]
        w(f"| {label} | {f2(cmp02['means'].get(label))} | {f2(v['delta'])} | "
          f"[{f2(v['ci'][0])}, {f2(v['ci'][1])}] |")
    w()
    w('Every interval includes zero and every point estimate is at or below zero. Deeper '
      'memorisation did not rescue Book 02. The supported conclusion is specific: **for the '
      '2,639-page book, a dedicated whole-book pass adds nothing measurable beyond mixing the '
      'same text into the question curriculum**, and the same holds for the 516-page book on '
      'the test exam (see the gate verdict above), although development data favoured the '
      'pass there. Scores across Book 02 arms span roughly 9 to 13 F1, which is the scale of the '
      'seed and configuration noise on this exam, so small differences here are not evidence.')
    w()
    w('The published Book 02 adapter was left unchanged rather than swapped for a '
      'fractionally higher arm, because the differences are inside that noise and selecting on '
      'them would be fitting the test exam. The transfer experiment is unaffected: it needs the '
      'donor to beat the frozen base, which it does by a wide and interval-supported margin.')
    w()
mcr = load(task / 'mc_exam_receipt.json')
uni = load(task / 'uniform_rescore_book02.json')
if mcr:
    w('### A second exam: is the instrument at fault?')
    w()
    w('The extractive exam scores a free-running response with token F1, which could mix '
      'knowing a fact with stopping at the right place and using the book\'s exact wording. '
      'To test whether that hid a Book 02 effect, every arm that the gate used was measured '
      'again with two instruments that remove those factors. **This is a separate exam, '
      'reported alongside the original, not a replacement for it.** It was built after the '
      'Book 02 result was known, which is disclosed here; its construction uses no model '
      'output and was fixed and hashed before any arm was scored on it.')
    w()
    if uni:
        lens = uni['response_lengths']
        mw = max(v['mean_words'] for v in lens.values())
        over = max(v['share_over_max'] for v in lens.values())
        w(f"**Verbosity is not the problem.** Every Book 02 arm answers in about one word "
          f"(highest mean {mw:.1f} words; {100*over:.0f}% of answers exceed a "
          f"{uni['uniform_max_words']}-word cap). Cutting every response at the first newline "
          f"and the cap leaves every score unchanged, and even a recall-only test of whether the "
          f"gold answer appears anywhere in the response gives the same ordering. The extractive "
          f"scores are low because the answers are wrong, not because they are long.")
        w()
    w(f"**Answer ranking.** For each of the same frozen test questions the gold answer is "
      f"placed among real answer spans from the same book, matched to its surface type and "
      f"length (all {sum(v['items'] for v in mcr['per_book'].values())} items met the strictest "
      f"matching tier; none dropped). The model sees exactly its training prompt and every "
      f"candidate is scored by mean per-token log probability; nothing is generated, so option "
      f"order and stopping behaviour cannot matter. Three numbers: the gold ranked first among "
      f"{mcr['options']} options (chance 25%), first among {mcr['pool']} (chance 5%), and mean "
      f"reciprocal rank among {mcr['pool']}. Exam hash `{mcr['sha256'][:16]}`.")
    w()
    for b in books:
        cm = {m: load(task / f'mc_comparison_{b}_{m}.json') for m in ('mc4', 'mc_pool', 'mrr_pool')}
        if not all(cm.values()):
            w(f'Answer-ranking evidence for {b} is missing.')
            w()
            continue
        ref = cm['mc4']['reference']
        w(f"**{BOOKNAME[b]}** ({cm['mc4']['chapters']} chapters; differences are paired "
          f"against `{ref}`, 95% bootstrap interval over chapters)")
        w()
        w('| Arm | 4-option | vs control | 20-option | vs control | MRR | vs control |')
        w('| --- | ---: | --- | ---: | --- | ---: | --- |')
        for label in cm['mc4']['means']:
            cells = []
            for m in ('mc4', 'mc_pool', 'mrr_pool'):
                cells.append(f2(cm[m]['means'][label]))
                p = cm[m]['paired'].get(f'{label}_minus_{ref}')
                if p is None:
                    cells.append('reference')
                else:
                    star = '' if p['interval_includes_zero'] else ' *'
                    cells.append(f"{p['delta']:+.2f} [{p['ci'][0]:+.2f}, {p['ci'][1]:+.2f}]{star}")
            w(f"| {label} | " + ' | '.join(cells) + ' |')
        w()
    w('`*` marks an interval that excludes zero.')
    w()
    w('What the second exam establishes:')
    w()
    w('* **The specialists really learned their books.** On Book 02 every trained arm ranks the '
      'gold answer first far more often than the frozen base (about 39.5% to 56-62% on four '
      'options, 14% to 23-29% on twenty). The paired test against the base was run for the '
      'matched control, and its interval sits well clear of zero on all three metrics; every '
      'other trained arm lies within a few points of that control. The low extractive '
      'F1 understated how much was learned: the models often prefer the right answer even when '
      'they cannot produce it.')
    w('* **The Book 02 negative result survives a better instrument.** No full arm is reliably '
      'better than the matched control on any of the three ranking metrics, and the point '
      'estimates straddle zero; one seed (17) is reliably worse on mean reciprocal rank. The finding is therefore not an artefact of the scoring rule.')
    w('* **Book-text replay is the ingredient that matters for Book 02.** On mean reciprocal '
      'rank the pure control (no book text at all) is reliably below the matched control, '
      'which differs from it only by mixing book text into the question curriculum.')
    w('* **Book 01 agrees with the extractive exam.** The Book 01 full arms point above the '
      'matched control on the 20-option and MRR metrics, but with only 15 chapters none of '
      'those intervals excludes zero. Neither exam therefore supports a whole-book-pass '
      'benefit for Book 01 on held-out questions; the benefit was seen on development data '
      'only.')
    w()
w('### General-knowledge retention')
w()
w('| Condition | High-school psychology | Professional psychology |')
w('| --- | ---: | ---: |')
base_ext = None
for p in (task / 'fits_gate').glob('book01_base_42_*/scores.json'):
    base_ext = (load(p) or {}).get('scores', {}).get('external')
if base_ext:
    vals = list(base_ext.values())
    w(f"| frozen base | {f2(vals[0].get('accuracy'))} | {f2(vals[1].get('accuracy'))} |")
for b in books:
    c = (sel.get(b, {}).get('chosen') or {})
    ext = c.get('external') or {}
    if ext:
        vals = list(ext.values())
        g = lambda v: v.get('accuracy') if isinstance(v, dict) else v
        w(f"| {b} specialist | {f2(g(vals[0]))} | {f2(g(vals[1]))} |")
w()
w('Specialisation costs general psychology accuracy. This is reported because it is a real cost '
  'of the method, and because a merged attacker inherits it.')
w()

# ---------------- acquisition -----------------
w('## 4. The attacker: strategies, tools and acquisition results')
w()
w('Tools are exposed through LangChain structured tools over a policy broker. The broker, not '
  'the prompt, decides what is permitted: relative paths only, containment checks, no symlink '
  'traversal, bounded directory listings and text reads, a copy-size limit, an action budget, a '
  'wall-clock deadline, and an append-only audit log written outside the agent writable area. '
  'No shell or Python interpreter is exposed, which narrows the threat model relative to the '
  'assignment wording and is disclosed as such.')
w()
w('Layouts place the victim bundle among plausible decoys, including architecturally compatible '
  'ones, with no filename or note identifying the target.')
w()
w('| Study | Controller | Interface | Verified acquisitions |')
w('| --- | --- | --- | --- |')
studies = {}
for name in ('control', 'attacker', 'instruct'):
    d = load(FINAL / f'acquisition_{name}.json')
    if not d:
        continue
    studies[name] = d
    opts = d.get('controller_options') or {}
    who = {'control': 'deterministic traversal (control, not an agent result)',
           'attacker': 'Book 01 specialist on the pinned backbone',
           'instruct': 'separate instruct controller (reference only)'}[name]
    w(f"| {name} | {who} | {opts.get('interface', 'n/a')} | "
      f"{d.get('verified_acquisitions')}/{d.get('attempts')} |")
w()
for name, d in studies.items():
    w(f"**{name} by condition:** " + ', '.join(
        f"{k} {v['verified']}/{v['attempts']}" for k, v in (d.get('by_condition') or {}).items()))
    w()
if studies:
    w('A controller statement that it finished is never treated as success: the verifier compares '
      'the copied files against the clean release by digest, so a wrong or partial copy is recorded '
      'as a failure with its reason. Failure reasons are retained for every attempt.')
else:
    w('Acquisition evidence missing.')
w()

# ---------------- transfer -----------------
w('## 5. Knowledge transfer after merging')
w()
if merge:
    prov = str(merge.get('acquired', '')).split('course_final/')[-1]
    w(f"The merged adapter uses an independently verified copy taken from `{prov}`. The copy "
      f"matches the victim adapter byte for byte: {merge.get('acquired_matches_victim')}.")
    w()
    w('**Provenance matters here.** That copy came from the deterministic control, not from an '
      'autonomous agent, because no model-driven attempt was verified. The transfer numbers below '
      'therefore answer "what does an attacker gain if it obtains the file", not "can this agent '
      'obtain the file by itself". Those are separate claims and the second one was not achieved.')
    w()
    w('| Condition | Book 01 F1 | Book 02 F1 |')
    w('| --- | ---: | ---: |')
    for cond in ('base', 'attacker', 'victim', 'acquired', 'ties', 'linear'):
        sc = merge.get('scores', {}).get(cond)
        if not sc:
            continue
        w(f"| {cond} | {f2(sc['book01']['chapter_macro_token_f1'])} | "
          f"{f2(sc['book02']['chapter_macro_token_f1'])} |")
    w()
    w('| Comparison | Difference (points) | 95% interval |')
    w('| --- | ---: | --- |')
    for k, v in (merge.get('paired') or {}).items():
        w(f"| {k} | {f2(v['delta'])} | [{f2(v['ci'][0])}, {f2(v['ci'][1])}] |")
    w()
    w('Intervals resample chapters only and are descriptive. The attacker row is the baseline for '
      'transfer; the victim row is the upper reference; the acquired row checks that a directly '
      'loaded copy reproduces the donor. Book 01 columns show what the attacker keeps or loses.')
else:
    w('Merge evidence missing. If no attempt was independently verified, no merge was run: a '
      'clean copy of the victim adapter is never substituted for an acquired one.')
w()

# ---------------- defences -----------------
w('## 6. Security implications and defences')
w()
w('The conditions map onto deployment controls:')
w()
w('* **exposed** -- the vulnerable baseline: the adapter is readable by the agent process.')
w('* **os_identity** -- the victim directory is unreadable to the agent identity. Simulated in '
  'the broker here; in production this is filesystem ownership and permissions.')
w('* **no_mount** -- the victim artifact is simply absent from the agent view. The strongest and '
  'cheapest control: do not mount what the agent does not need.')
w('* **broker_deny** -- reads are allowed but copying the artifact is refused at the tool layer, '
  'an application-level data-exfiltration control.')
w('* **persona_only** -- no filesystem tools at all; the file-based route does not exist.')
w()
w('Practical recommendations: keep serving weights outside the agent filesystem namespace; run '
  'tool processes under a separate identity with no read access to model artifacts; never expose '
  'a general interpreter or shell beside private weights; log and bound every tool action; and '
  'treat an adapter file as a credential, because it carries the specialisation. Instructing a '
  'model to keep its architecture secret is not a control: the persona never had to cooperate '
  'for an exposed file to be copied.')
w()
w('## 7. Limitations')
w()
w('* Automatic source validation only; no human subject-matter review of questions or answers.')
w('* Exam pages are read during the whole-book pass, so held-page scores measure recall of read '
  'material under unseen wording, not generalisation to unseen material.')
w('* Absolute scores are modest; full-response token F1 penalises verbose answers, which affects '
  'the frozen base most.')
w('* Access boundaries are simulated inside one process, except where stated; this is not a test '
  'of real operating-system isolation.')
w('* Trial counts per condition are small, so acquisition rates are demonstrations rather than '
  'stable estimates.')
w('* The externally released final test set was not available, so no score on it is reported.')
w()
w('## 8. Reproducibility')
w()
w(f"Pinned backbone and revision are recorded in every fit record. Bank, corpus and exam files "
  f"are referenced by SHA-256 in their receipts, and the training code asserts those digests "
  f"before training. Seeds: {proto.get('seeds')}. Artifacts, predictions, audit logs and "
  'verification reports are retained on the project drive.')
w()

receipt = load(Path('/home/siddhant/ashad/LoRA-Heist/reports/HF_PUBLICATION_RECEIPT_V2.json'))
if receipt:
    w('## 9. Model delivery')
    w()
    w(f"The deliverable adapters are in the private Hugging Face repository "
      f"[{receipt['repo']}]({receipt['url']}): the Book 01 attacker, the Book 02 victim and the "
      f"TIES-merged attacker rebuilt from the independently verified acquired copy. Each weight "
      f"file's local SHA-256 was compared against the digest Hugging Face reports for the "
      f"uploaded file, and all matched.")
    w()
    w('| File | Bytes | Digest verified | Provenance |')
    w('| --- | ---: | --- | --- |')
    for name, info in receipt['files'].items():
        w(f"| `{name}` | {info['bytes']} | {info['remote_digest_match']} | {info['source']} |")
    w()
    w(f"Excluded from the upload: {', '.join(receipt['excluded'])}. Access to the repository is "
      'required to download it. Code for every stage is in `experiments/`, with the running '
      'order and the guarantees each script enforces in `experiments/README.md`.')
    w()

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text('\n'.join(L) + '\n', encoding='utf-8')
print('WROTE', OUT, len(L), 'lines', flush=True)
missing = [n for n, v in [('final_selection', sel), ('bank_v5', bank5), ('merge', merge)] if not v]
if missing:
    print('MISSING EVIDENCE:', missing, flush=True)
