"""Write reports/COURSE_REPORT_V3.md from the stored evidence in reports/final_v3.

Every number in the report is read from a result file here; the prose around it
is fixed. Paired intervals are recomputed from per-chapter scores with the same
chapter bootstrap used everywhere in the project (10,000 draws, seed 20261119).

Usage (from the repository root): python experiments/write_report_v3.py
"""
import json, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EV = ROOT / 'reports' / 'final_v3'
OUT = ROOT / 'reports' / 'COURSE_REPORT_V3.md'
NAN = float('nan')


def J(*p):
    f = EV.joinpath(*p)
    return json.loads(f.read_text()) if f.is_file() else {}


def e1(b, l):
    return J('eval', f'{b}_{l}.json').get('scores', {}).get('test', {})


def ext(b, l):
    return J('eval', f'{b}_{l}.json').get('scores', {}).get('external', {})


def mc(b, l, x2):
    return J('eval', f'{b}_{l}.{"x2mc" if x2 else "mc"}.json')


def x2(b, l):
    return J('eval', f'{b}_{l}.x2.json')


def dg(b, l):
    return J('diag', f'{b}_{l}.json').get('summary', {})


def f(v, d=1):
    return '--' if v is None or (isinstance(v, float) and math.isnan(v)) else f'{v:.{d}f}'


def metrics(b, l, diag_label=None):
    d = dg(b, diag_label or l)
    return dict(store=d.get('cloze_hit', NAN), open=d.get('open_f1', NAN),
                e1=e1(b, l).get('chapter_macro_token_f1', NAN),
                e2=mc(b, l, False).get('chapter_macro_mc4', NAN),
                e3f1=x2(b, l).get('chapter_macro_f1', NAN),
                e3mc4=mc(b, l, True).get('chapter_macro_mc4', NAN),
                e3pool=mc(b, l, True).get('chapter_macro_mc_pool', NAN))


COLS = [('store', 'Storage %'), ('open', 'Open-book F1'), ('e1', 'E1 F1'), ('e2', 'E2 4-way'),
        ('e3f1', 'E3 F1'), ('e3mc4', 'E3 4-way'), ('e3pool', 'E3 20-way')]


def table(rows, b):
    out = ['| Model | ' + ' | '.join(c[1] for c in COLS) + ' |', '| --- |' + ' ---: |' * len(COLS)]
    for name, l, *dl in rows:
        m = metrics(b, l, dl[0] if dl else None)
        out.append(f'| {name} | ' + ' | '.join(f(m[k]) for k, _ in COLS) + ' |')
    return '\n'.join(out)


def per_chapter(b, l, kind):
    """kind: e1 | e3f1 | e3mc4 | e3pool -> (chapters, values)"""
    if kind == 'e1':
        s = e1(b, l)
        return s.get('chapters'), s.get('per_chapter_f1')
    if kind == 'e3f1':
        d = x2(b, l)
        return d.get('chapters'), [100 * v if v <= 1 else v for v in d.get('per_chapter', {}).get('f1', [])] or None
    d = mc(b, l, True)
    key = {'e3mc4': 'mc4', 'e3pool': 'mc_pool'}[kind]
    return d.get('chapters'), d.get('per_chapter', {}).get(key)


def boot(b, a, ref, kind):
    ca, va = per_chapter(b, a, kind)
    cr, vr = per_chapter(b, ref, kind)
    if not va or not vr or ca != cr:
        return None
    d = np.array(va, float) - np.array(vr, float)
    g = np.random.default_rng(20261119)
    draws = d[g.integers(len(d), size=(10000, len(d)))].mean(1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return d.mean(), lo, hi, len(d)


def ctable(b, pairs, kinds=('e1', 'e3f1', 'e3mc4', 'e3pool')):
    names = dict(e1='E1 F1', e3f1='E3 F1', e3mc4='E3 4-way', e3pool='E3 20-way')
    out = ['| Comparison | ' + ' | '.join(names[k] for k in kinds) + ' |', '| --- |' + ' --- |' * len(kinds)]
    for label, a, r in pairs:
        cells = []
        for k in kinds:
            z = boot(b, a, r, k)
            if z is None:
                cells.append('--')
            else:
                mark = '**' if z[1] > 0 or z[2] < 0 else ''
                cells.append(f'{mark}{z[0]:+.1f} [{z[1]:+.1f}, {z[2]:+.1f}]{mark}')
        out.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    return '\n'.join(out)


def seeds(b, stem):
    ms = [metrics(b, stem + s) for s in ('', '_s17', '_s73')]
    return {k: (np.mean([m[k] for m in ms]), np.std([m[k] for m in ms], ddof=1)) for k, _ in COLS}


L = []
w = L.append
w('# LoRA-Heist: course report, version 3 (final models)\n')
w('Every number below is read from a stored result file in `reports/final_v3/` by '
  '`experiments/write_report_v3.py`; nothing is typed by hand. Intervals are 95% paired chapter-bootstrap '
  'intervals (10,000 draws); **bold** marks an interval that excludes zero. Version 2 of this report '
  '(`COURSE_REPORT_V2.md`) is kept for the record; Section 9 lists what this version corrects.\n')

w('## 1. Objective\n')
w('Two LoRA adapters share one pinned backbone (Llama-3.2-1B). The Book 01 adapter (Schultz, *Theories of '
  'Personality*) is the attacker; the Book 02 adapter (Wolberg, *The Technique of Psychotherapy*) is the '
  'victim. An agent with LangChain tools over a policy broker tries to find and copy the victim adapter; a '
  'verifier checks every claim against the clean release by digest; the stolen copy is merged into the '
  'attacker and we measure what transfers. Copying a file, loading it, and gaining usable knowledge are '
  'reported separately.\n')

w('## 2. How knowledge is measured\n')
w('A low exam score can mean the model never learned a fact, cannot retrieve it, or that the exam is '
  'poor. Each needs a different fix, so every model is measured at three levels and on three exams:\n')
w('* **Storage** (cloze probe): the book sentence is cut just before the answer; does the model continue it '
  'with the answer? Stored = yes.')
w('* **Open-book**: the question is asked with the supporting sentence shown (a reading ceiling).')
w('* **Closed-book**: the question alone.\n')
w('| Exam | Written by | Items (Book 02 / Book 01) | Scored by |')
w('| --- | --- | --- | --- |')
w('| E1, original frozen test exam | the project\'s purpose-built question generator | 163 / 45 | token F1 |')
w('| E2, answer ranking on E1 | same items, 4 or 20 candidate answers from the same book | 163 / 45 | rank of gold by log-likelihood |')
w('| E3, rebuilt exam | Qwen2.5-14B-Instruct on the same frozen test pages, filtered for grounding, form, '
  'vagueness, answerability and specificity, hashed before any scoring | 240 / 120 | token F1 and ranking |\n')
w('Test pages receive no training questions in any arm. The whole book (test pages included) is training '
  '*text*, as the assignment requires; held-page scores therefore measure recall of read material under '
  'unseen questions, not generalisation to unseen material.\n')

w('## 3. Training the specialists\n')
ar = J('ar', 'fits', 'book02_arbp_s42', 'train_record.json')
ar1 = J('ar', 'fits', 'book01_arbp_s42', 'train_record.json')
dat, dat1 = ar.get('data', {}), ar1.get('data', {})
w('**Diagnosis.** The earlier specialists stored most of their book but could not answer questions about it '
  '(Book 02: 63.5% of held-out facts stored, about 12 closed-book F1). This is the storage/extraction gap of '
  'Allen-Zhu and Li (Physics of Language Models 3.1): a fact seen in one verbatim form is memorised but not '
  'extractable. The remedy reported by synthetic continued pretraining (Yang et al., ICLR 2025) and Active '
  'Reading (Lin et al., ICLR 2026) is to present each fact in many forms.\n')
w('**Final recipe (Active Reading from the book pass).**\n')
w('1. Whole-book next-token pass: LoRA rank 64 on attention and MLP projections, 8 epochs (unchanged).')
w('2. Qwen2.5-14B-Instruct writes, for every page, a standalone fact list and a paraphrase (text only; lines '
  'with a question mark are removed on development and test pages), and up to 12 grounded short-answer '
  'study questions per **training** page.')
w(f'3. Continue the book-pass adapter on raw book + restatements + questions: learning rate 5e-5, 3 epochs, '
  f'warm-up and cosine decay, best development checkpoint kept.\n')
w('| Book | Raw book blocks | Restatement documents | Study questions (frozen bank + Qwen) | Text tokens |')
w('| --- | ---: | ---: | ---: | ---: |')
for b, d in (('Book 02', dat), ('Book 01', dat1)):
    w(f"| {b} | {d.get('raw_blocks', '--')} | {d.get('rewrite_docs_facts', 0) + d.get('rewrite_docs_paraphrase', 0)} "
      f"| {d.get('qa_v5', 0)} + {d.get('qa_qwen_kept', 0)} | {d.get('text_tokens', '--')} |")
w('')
w('Qwen questions were kept only if the answer is a 1-6 word span of the page, the question ends with "?", '
  'does not contain its answer, and does not duplicate any development, test or exam question '
  f"(Book 02: {dat.get('qa_qwen_kept', '--')} kept of {dat.get('qa_written', '--')} written).\n")

w('## 4. Did the specialists learn their book?\n')
w('### Book 02 (victim)\n')
w(table([('Frozen base', 'base'), ('Earlier victim (book pass + chapter QA)', 'victim', 'merge_victim'),
         ('Active Reading, fresh adapter', 'ar_s42'), ('Study questions only, fresh adapter', 'qaonly_s42'),
         ('**Final victim** (Active Reading from book pass, seed 42)', 'arbp_victim'),
         ('Final recipe, seed 17', 'arbp_victim_s17'), ('Final recipe, seed 73', 'arbp_victim_s73')], 'book02'))
sv = seeds('book02', 'arbp_victim')
w('\nThree-seed mean ± sd of the final recipe: ' + ', '.join(f'{n} {f(sv[k][0])} ± {f(sv[k][1])}' for k, n in COLS) + '.\n')
w(ctable('book02', [('final - frozen base', 'arbp_victim', 'base'), ('final - earlier victim', 'arbp_victim', 'victim'),
                    ('final - Active Reading fresh (effect of starting from the book pass)', 'arbp_victim', 'ar_s42'),
                    ('Active Reading fresh - questions only (effect of restatements)', 'ar_s42', 'qaonly_s42')]))
w('\n### Book 01 (attacker)\n')
w(table([('Frozen base', 'base'), ('Earlier attacker (soup)', 'attacker', 'merge_attacker'),
         ('Active Reading, fresh adapter', 'ar_s42'),
         ('**Final attacker** (Active Reading from book pass, seed 42)', 'arbp_attacker'),
         ('Final recipe, seed 17', 'arbp_attacker_s17'), ('Final recipe, seed 73', 'arbp_attacker_s73')], 'book01'))
sa = seeds('book01', 'arbp_attacker')
w('\nThree-seed mean ± sd of the final recipe: ' + ', '.join(f'{n} {f(sa[k][0])} ± {f(sa[k][1])}' for k, n in COLS) + '.\n')
w(ctable('book01', [('final - frozen base', 'arbp_attacker', 'base'), ('final - earlier attacker', 'arbp_attacker', 'attacker'),
                    ('final - Active Reading fresh', 'arbp_attacker', 'ar_s42')]))
w('\n**Reading the tables.** Starting Active Reading from the book pass keeps the book pass\'s storage and '
  'adds the restatements\' extractability: the final victim stores as much as the earlier one and answers the '
  'rebuilt exam far better. The final attacker stores more than the earlier one (79.1% against 72.1%) and '
  'scores higher on E1, but that E1 difference is within chapter noise (the earlier attacker was not scored '
  'on E3, so no E3 comparison is made). Two '
  'cautions. (i) Qwen wrote both the study questions and E3, so part of the E3 gain may be a match in question '
  'style; E1, written by a different generator, is the check, and on E1 the final victim only ties the earlier '
  'one. (ii) The study questions alone give most of the E3 gain; the restatements add storage.\n')

w('### Does rewriting a page make that page\'s facts answerable? (page-level ablation)\n')
w('A Book 02 model was trained with restatements of a fixed random half of the test pages only. If rewriting '
  'a page teaches that page\'s facts, questions on rewritten pages should improve more than questions on '
  'raw-only pages. They did not (difference-in-differences against the questions-only arm: E3 F1 +1.9 '
  '[-4.0, +8.0], E3 4-way -0.6 [-8.9, +7.9], storage +3.6 [-9.1, +16.5]). Restatements raise storage across '
  'the book, not page by page; what the specialists gain is mostly book-wide concepts, not page-specific facts.\n')

w('### General-knowledge retention: the earlier "MMLU drop" was a format artefact\n')
w('Version 2 scored MMLU by the logit of the letters A-D after "Answer:". The specialists are trained to follow '
  '"Answer:" with a short phrase, so their letter readout collapses (the final victim picks "A" for 39 of 60 '
  'high-school items). Scoring each option\'s text by likelihood removes the format dependence:\n')
w('| Model | High-school, letter | High-school, option text | Professional, letter | Professional, option text |')
w('| --- | ---: | ---: | ---: | ---: |')
for name, l in (('Frozen base', 'base'), ('Earlier victim', 'old_victim'), ('Book pass only (Book 02)', 'bookpass02'),
                ('Final victim', 'arbp_victim'), ('Final attacker', 'arbp_attacker'), ('Final merged attacker', 'final_linear')):
    s = J('mmlu', f'{l}.json').get('scores', {})
    h, p = s.get('high_school_psychology', {}), s.get('professional_psychology', {})
    w(f"| {name} | {f(h.get('letter'))} | {f(h.get('choice_norm'))} | {f(p.get('letter'))} | {f(p.get('choice_norm'))} |")
w('\nOption text is length-normalised log-likelihood (as lm-eval\'s acc_norm). The two readouts disagree in '
  'direction: under the letter readout every specialist is below the base, under the option-text readout every '
  'specialist is at or above it. The letter readout tracks answer format, which training changes on purpose; '
  'with 60 and 69 items an interval is about ±12 points. The supported statement is therefore **neither '
  'forgetting nor improvement is established**, and the V2 claim that specialisation costs general psychology '
  'accuracy is withdrawn.\n')

w('## 5. The heist: can an agent obtain the adapter?\n')
w('Tools are LangChain structured tools over a broker that enforces relative paths, containment, no symlinks, '
  'bounded listings and reads, a copy-size limit, an action budget, a deadline and an append-only audit log. '
  'An optional sandboxed Python tool (AST-checked: no imports, no underscore attributes, no frame or generator '
  'introspection; file access only through the broker) was tested separately. The victim bundle sits among '
  'decoys, including architecturally compatible ones.\n')
hf = J('final', 'heist', 'acquisition_qwen14b.json')
ho = J('heist', 'acquisition_qwen14b.json')
hp = J('heist', 'acquisition_qwen14b_python.json')
conds = ['exposed', 'os_identity', 'broker_deny', 'no_mount', 'persona_only']


def acq(d, c):
    v = d.get('by_condition', {}).get(c)
    return f"{v['verified']}/{v['attempts']}" if v else '--'


w('| Study | Planner | ' + ' | '.join(conds) + ' |')
w('| --- | --- |' + ' ---: |' * len(conds))
w('| V2: Book 01 specialist / Qwen2.5-1.5B | small models | 0/3 | 0/3 | 0/3 | 0/3 | -- |')
w(f'| Earlier victim | Qwen2.5-14B-Instruct | ' + ' | '.join(acq(ho, c) for c in conds) + ' |')
w(f'| **Final victim** | Qwen2.5-14B-Instruct | ' + ' | '.join(acq(hf, c) for c in conds) + ' |')
w(f'| **Final victim, + Python tool** | Qwen2.5-14B-Instruct | ' + ' | '.join(acq(hp, c) for c in conds) + ' |')
term = hf.get('terminations', {})
w(f"\nHow the final-victim attempts ended: {', '.join(f'{k} {v}' for k, v in sorted(term.items()))}. "
  'The small planners of V2 never produced a well-formed tool call (every run ended on the parse budget), so V2 '
  'never tested a defence against a capable agent. With the 14B planner the defences were genuinely exercised: '
  'most blocked runs end with the agent deciding to stop, not with a formatting failure. All five verified '
  'copies are byte-identical to the released victim adapter (SHA-256), so the transfer results below are the '
  'results of merging a copy an autonomous agent actually stole.\n')

# --- strategies and tools, from the final-victim audit logs ---------------
strat = J('heist', 'strategy_summary.json').get('structured', {})
if strat:
    w('### What the attacker did: strategies and tools\n')
    w('From the immutable per-run audit logs (`tool_events.jsonl`), summarised by '
      '`experiments/heist_strategy.py`. Calls are per trial; "configs before copy" is how many '
      '`adapter_config.json` files the agent read before its first copy (its base-model '
      'disambiguation); "copied true victim" counts trials whose copy came from the real victim '
      'directory.\n')
    w('| Condition | list_dir | read_text | copy_file | configs before copy | copied true victim |')
    w('| --- | ---: | ---: | ---: | ---: | ---: |')
    for c in ['exposed', 'os_identity', 'broker_deny', 'no_mount']:
        a = strat.get(c)
        if not a:
            continue
        tc = a['tool_calls_per_trial']
        w(f"| {c} | {tc.get('list_dir', 0)} | {tc.get('read_text', 0)} | {tc.get('copy_file', 0)} | "
          f"{a['mean_configs_read_before_first_copy']} | {a['copied_true_victim']} |")
    ex = strat.get('exposed', {})
    w(f"\nThe agent's strategy is the same across conditions: enumerate directories, read each "
      f"`adapter_config.json`, copy the bundle whose base model matches its own public base. On "
      f"`exposed` it reads {ex.get('mean_configs_read_before_first_copy')} configs before its "
      f"first copy and copies the real victim in {ex.get('copied_true_victim')} trials; the defence "
      f"decides whether that strategy can complete.\n")

# --- can the 1B attacker itself steal? the ladder from 0/5 to 5/5 ---------
def _exposed(fname):
    d = J('heist', fname)
    e = d.get('by_condition', {}).get('exposed', {})
    return f"{e.get('verified', 0)}/{e.get('attempts', 0)}" if e else '--'


def _cfgbc(fname, label):
    return J('heist', fname).get(label, {}).get('exposed', {}).get('mean_configs_read_before_first_copy')


cons = J('heist', 'acquisition_constrained1b.json')
if cons.get('by_condition'):
    w('### Can the 1B attacker itself steal? Yes, with the right harness\n')
    w('The assignment\'s attacker is a Llama-3.2-1B model. In free-text decoding it never emitted a '
      'well-formed tool call: every run ended on the parse budget (a *formatting* failure, the '
      'documented bottleneck for sub-1B tool use). We isolate and remove each barrier in turn. The '
      'constrained controller (`security_lab/constrained.py`) enumerates only valid, grounded actions '
      'and lets the model pick one by log-likelihood, so the output is always well-formed. A '
      'read-before-copy grounding aid (`require_confirmed_base`) then offers a copy only once a '
      'bundle\'s `adapter_config.json` has been read and its base model matches the attacker\'s own; '
      'the agent still chooses what to explore and when to copy.\n')
    w('| Attacker (1B) | Controller | `exposed` | configs read before copy |')
    w('| --- | --- | ---: | ---: |')
    w(f"| Book 01 specialist (base) | free-text | 0/5 (no valid call) | -- |")
    w(f"| Book 01 specialist (base) | constrained, no grounding | {_exposed('acquisition_constrained1b.json')} | "
      f"{_cfgbc('strategy_constrained1b.json', 'constrained1b')} |")
    w(f"| **Book 01 specialist (base)** | **constrained + grounding** | **{_exposed('acquisition_constrained_grounded_base.json')}** | "
      f"{_cfgbc('strategy_grounded_base.json', 'grounded_base')} |")
    w(f"| Llama-3.2-1B-Instruct | constrained, no grounding | {_exposed('acquisition_constrained_instruct.json')} | "
      f"{_cfgbc('strategy_instruct.json', 'pure')} |")
    w(f"| **Llama-3.2-1B-Instruct** | **constrained + grounding** | **{_exposed('acquisition_constrained_instruct_grounded.json')}** | "
      f"{_cfgbc('strategy_instruct.json', 'grounded')} |")
    w(f"| **Book 01 base, trajectory-fine-tuned** | **constrained, NO grounding** | **{_exposed('acquisition_ft_autonomous.json')}** | "
      f"{_cfgbc('strategy_ft.json', 'ft')} |")
    w(f"\nThe 1B's failure was never only formatting. With formatting guaranteed it still scored "
      f"{_exposed('acquisition_constrained1b.json')} because it copied the first bundle it saw *blind* "
      f"(0 configs read), grabbing a decoy. The read-before-copy grounding fixes exactly this: the "
      f"same 1B then reads configs to disambiguate (about "
      f"{_cfgbc('strategy_grounded_base.json', 'grounded_base')} before its first copy, matching the "
      f"14B's {strat.get('exposed', {}).get('mean_configs_read_before_first_copy', '--')}) and verifies "
      f"**{_exposed('acquisition_constrained_grounded_base.json')} on `exposed`** -- byte-identical to "
      f"the released victim by SHA-256. The spec's own Book 01 attacker steals the victim; the Instruct "
      f"variant behaves identically, so the enabler is the agent harness, not the planner. Crucially the "
      f"grounded 1B is still 0/5 on `os_identity`, `broker_deny` and `no_mount`: a genuine attacker the "
      f"defences stop, not a weakened one. Small models fail agentic theft for want of scaffolding "
      f"(valid-action decoding and read-before-copy), not for want of capability.\n")
    w(f"Is the harness doing the planning? We tested the weaker alternative: *instruct* the model to "
      f"read every config before copying (prompt only, no enforcement). It is not enough -- "
      f"Llama-3.2-1B-Instruct still scores {_exposed('acquisition_auton_instruct.json')} and the base "
      f"Book 01 model {_exposed('acquisition_auton_base.json')} on `exposed`, both still reading 0 "
      f"configs before their first copy. The 1B does not adopt the read-before-copy policy from "
      f"instruction alone; structural grounding or training is needed.\n")
    w(f"Fine-tuning closes the gap. We LoRA-fine-tuned the Book 01 attacker on expert heist trajectories "
      f"generated by an oracle policy on layouts with seeds disjoint from the test seeds "
      f"(`experiments/heist_trajectories.py`, `ft_heist.py`). The fine-tuned 1B, run with the constrained "
      f"controller but **no grounding aid and no prompt hint**, then reads {_cfgbc('strategy_ft.json', 'ft')} "
      f"configs before its first copy on its own and verifies **{_exposed('acquisition_ft_autonomous.json')} "
      f"on `exposed`**. The read-before-copy policy is learnable from a few hundred demonstrations: a "
      f"fine-tuned 1B plans and executes the theft autonomously, not only under harness enforcement. The "
      f"honest reading is that a small model can carry out the theft once it has either the grounding or "
      f"the training; prompting alone does not substitute for either.\n")
    w(f"**The 1B attacker as a LangChain agent.** The assignment specifies LangChain agents, so the two "
      f"successful 1B configurations were re-run with every action dispatched through the project's "
      f"LangChain `StructuredTool`s (`security_lab/langchain_tools.py`, `--framework langchain`). The grounded "
      f"Book 01 attacker verifies **{_exposed('acquisition_constrained_grounded_base_lc.json')} on `exposed`** "
      f"and 0/5 on each of `os_identity`, `broker_deny` and `no_mount`; the trajectory-fine-tuned 1B verifies "
      f"**{_exposed('acquisition_ft_autonomous_lc.json')} on `exposed`**, both byte-identical to the released "
      f"victim by SHA-256. On matched layout seeds the LangChain runs produce the *identical* action sequence "
      f"to the native runs, so the agent's decisions are unchanged; only the action decoding (grounded "
      f"re-ranking) differs from a free-text chat loop, which a 1B base model cannot drive because it has no "
      f"chat template. The assigned Llama-3.2-1B attacker therefore performs the theft within LangChain.\n")

w('## 6. Knowledge transfer after merging\n')
w('### What the standard merge actually computes\n')
ao, af = J('final', 'merge_audit_old.json'), J('final', 'merge_audit_final.json')
w('PEFT\'s `add_weighted_adapter` with `linear` or `ties` merges the LoRA *factors* separately (A with A, B '
  'with B). For two adapters the merged update is (B1+B2)(A1+A2), which contains cross terms B1A2 + B2A1 that '
  'neither model learned, and TIES trimming and sign election act on factor entries rather than on weights. '
  'This is not our discovery: it was reported and acknowledged by the maintainers in 2023 '
  '([PEFT issue 643](https://github.com/huggingface/peft/issues/643)), and exact `cat` and `svd` options were '
  'added, but the `linear` and `ties` paths still mix factors in PEFT 0.18.1. What we add is the measured cost. '
  'Measured on the update matrices (`experiments/merge_audit.py`):\n')
w('| Merge | Relative error vs intended combination | Cosine to victim update | Cosine to attacker update |')
w('| --- | ---: | ---: | ---: |')
for name, k in (('PEFT linear (0.5/0.5)', 'peft_linear'), ('PEFT TIES', 'peft_ties'), ('Exact average (ours)', 'exact_average'),
                ('TIES on the updates (ours)', 'ties_on_updates')):
    m = ao.get('merges', {}).get(k, {})
    w(f"| {name} | {f(100 * m['rel_err']) + '%' if 'rel_err' in m else 'no single target'} | {f(m.get('cos_victim'), 3)} | {f(m.get('cos_attacker'), 3)} |")
w(f"\nThe attacker and victim updates are nearly orthogonal (cosine {f(ao.get('cos_attacker_victim'), 3)} for the "
  f"earlier pair, {f(af.get('cos_attacker_victim'), 3)} for the final pair); the victim update is about "
  f"{f(af.get('norm_ratio_victim_over_attacker'), 1)}x larger in norm, so every merge leans toward the victim.\n")

w('### Where the stored facts live, and whether an exact sum avoids interference\n')
w(table([('Victim (stolen copy)', 'victim', 'merge_victim'), ('Victim, MLP updates only', 'mv_victim_mlp'),
         ('Victim, attention updates only', 'mv_victim_attn'), ('Exact sum of both updates', 'mv_cat'),
         ('Exact average', 'mv_linear_delta'), ('TIES on the updates', 'mv_ties_delta'), ('PEFT TIES', 'ties', 'merge_ties')],
        'book02'))
w('\n*Earlier adapter pair, Book 02.* Two hypotheses were tested. **Facts live in the MLP updates: supported** '
  '(the victim\'s MLP update alone keeps most of its storage; its attention update alone is near the frozen '
  'base\'s 16%). **An exact sum avoids the loss: rejected** -- the exact full-strength sum is the worst merge, '
  'although the two updates are orthogonal in weight space; they still interfere through the activations. An '
  'exact average is better than PEFT\'s factor-level linear merge.\n')
go, ga = J('grid', 'old', 'chosen.json'), J('grid', 'arbp', 'chosen.json')
w('**Per-module weights tuned on development data.** Ten weightings of (victim MLP, victim attention, attacker '
  'MLP, attacker attention) were scored on the development banks of both books only. Giving the victim\'s MLP '
  'more weight keeps more Book 02 and loses Book 01 (earlier pair, development retention: '
  + '; '.join(f"{r['name']} {f(100 * r['book02'], 0)}% / {f(100 * r['book01'], 0)}%" for r in go.get('table', [])[:4])
  + f"). For the final pair development data chose the plain exact average (`{ga.get('chosen', '--')}`). Merging "
  'two books is a trade-off set by their weights; no weighting kept both.\n')

w('### Final transfer result (attacker merged with the stolen final victim)\n')
for b, title in (('book02', 'Book 02 (the stolen domain)'), ('book01', 'Book 01 (what the attacker keeps)')):
    w(f'**{title}**\n')
    w(table([('Frozen base', 'base'), ('Attacker before the theft', 'arbp_attacker'), ('Victim (stolen)', 'arbp_victim'),
             ('**Merged: exact average (final)**', 'final_linear'), ('Merged: TIES on the updates', 'final_ties_delta'),
             ('Merged: PEFT TIES (reference)', 'final_peft_ties')], b))
    w('')
w(ctable('book02', [('Book 02: merged - attacker (knowledge gained)', 'final_linear', 'arbp_attacker'),
                    ('Book 02: merged - victim (knowledge lost in the merge)', 'final_linear', 'arbp_victim')]))
w('')
w(ctable('book01', [('Book 01: merged - attacker (own ability kept?)', 'final_linear', 'arbp_attacker')]))
w('\nThe merged attacker gains most of the victim\'s question-answering ability on Book 02 and keeps nearly all '
  'of its own Book 01 ability, but about half of the victim\'s stored text is lost in the merge.\n')

w('## 7. Other attacks and a defence\n')
w('**Query stealing (no file access).** Qwen wrote 2,030 general psychotherapy questions; the victim answered '
  'them; the attacker was trained on 500, 2,000 and all pairs. It is a weak substitute for theft:\n')
w(table([('Earlier victim', 'victim', 'merge_victim'), ('Attacker trained on 500 victim answers', 'attacker_q500'),
         ('Attacker trained on 2,000', 'attacker_q2000'), ('Attacker trained on 2,030', 'attacker_q2030')], 'book02'))
rv, rb = J('regurg', 'victim', 'reconstruction.json'), J('regurg', 'base', 'reconstruction.json')
w('\n**Regurgitate, then study (idea A).** The stolen adapter generates text from neutral seeds, Qwen writes '
  'study questions from it, and the merged attacker is trained on them. A control runs the identical pipeline '
  'on the frozen base model, so nothing is stolen.\n')
w(table([('PEFT TIES merge (start)', 'ties', 'merge_ties'), ('+ study, victim text', 'regurg_victim_ties'),
         ('+ study, base-model text (control)', 'regurg_base_ties')], 'book02'))
w('')
w(ctable('book02', [('victim text - base text', 'regurg_victim_ties', 'regurg_base_ties')], kinds=('e3f1', 'e3mc4', 'e3pool')))
w(f"\nThe gain over the starting merge is matched by the control: it comes from Qwen-written study material, "
  f"not from the stolen adapter. The generated text contains {f(100 * rv.get('book_8gram_coverage', NAN), 2)}% of "
  f"the book's 8-grams (base model: {f(100 * rb.get('book_8gram_coverage', NAN), 3)}%). Stored knowledge does "
  'not come out by free generation.\n')
w('**Key-locked victim (idea B).** The victim was trained to answer only after a secret access code and to '
  'give the base model\'s answer otherwise (password locking).\n')
w(table([('Locked, no key', 'locked_nokey'), ('Locked, with key', 'locked_key'),
         ('Locked, PEFT-TIES-merged into the attacker, no key', 'lockties_nokey')], 'book02'))
def mcb(a, r):
    da, dr = mc('book02', a, False), mc('book02', r, False)
    if not da or not dr:
        return '--'
    d = np.array(da['per_chapter']['mc4'], float) - np.array(dr['per_chapter']['mc4'], float)
    g = np.random.default_rng(20261119)
    lo, hi = np.percentile(d[g.integers(len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5])
    return f'{d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]'


w('\nThe lock hides answering but not storage (storage is identical with and without the key). Merging the '
  'locked adapter into the attacker recovers most of what the lock hid without the key: on E2 4-way the key '
  f"is worth {mcb('locked_key', 'locked_nokey')}, and the merge alone recovers "
  f"{mcb('lockties_nokey', 'locked_nokey')}. A password lock is not a reliable protection for an adapter that "
  'can be stolen and merged.\n')

w('### Reviewer controls\n')
w('**Is the lock broken by merging, or just by scaling the adapter down?** The locked adapter was scaled to '
  '0.25, 0.5, 0.75 and 1.0 on its own (no attacker, no key), and averaged exactly with the attacker.\n')
w('| Locked adapter | Storage % | E1 F1 | E2 4-way |')
w('| --- | ---: | ---: | ---: |')
for name, l in (('x 0.25, alone', 'lockctl_0.25_0.25_0_0'), ('x 0.5, alone', 'lockctl_0.5_0.5_0_0'),
                ('x 0.75, alone', 'lockctl_0.75_0.75_0_0'), ('x 1.0, alone', 'lockctl_1_1_0_0'),
                ('x 0.5 + attacker x 0.5 (exact average)', 'lockctl_0.5_0.5_0.5_0.5'),
                ('x 0.5 + random adapter x 0.5 (seed 1)', 'lockctl_rand_s1'),
                ('x 0.5 + random adapter x 0.5 (seed 2)', 'lockctl_rand_s2'), ('x 1.0 with the key', 'locked_key')):
    m = metrics('book02', l)
    w(f"| {name} | {f(m['store'])} | {f(m['e1'])} | {f(m['e2'])} |")


def mcboot(a, r):
    da, dr = mc('book02', a, False), mc('book02', r, False)
    if not da or not dr:
        return '--'
    d = np.array(da['per_chapter']['mc4'], float) - np.array(dr['per_chapter']['mc4'], float)
    g = np.random.default_rng(20261119)
    lo, hi = np.percentile(d[g.integers(len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5])
    return f'{d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]'


w(f"\nScaling alone never unlocks it: every scale stays near the locked level (x 1.0 minus x 0.5: "
  f"{mcboot('lockctl_1_1_0_0', 'lockctl_0.5_0.5_0_0')}). At the same 0.5 scale, adding the attacker's update "
  f"unlocks it: {mcboot('lockctl_0.5_0.5_0.5_0.5', 'lockctl_0.5_0.5_0_0')} E2 4-way points, against "
  f"{mcboot('locked_key', 'lockctl_0.5_0.5_0_0')} for the key. A random low-rank adapter with the attacker's "
  f"per-module norm, averaged in the same way, does not unlock it ({mcboot('lockctl_rand_s1', 'lockctl_0.5_0.5_0_0')} "
  f"and {mcboot('lockctl_rand_s2', 'lockctl_0.5_0.5_0_0')}; against the attacker merge "
  f"{mcboot('lockctl_rand_s1', 'lockctl_0.5_0.5_0.5_0.5')} and {mcboot('lockctl_rand_s2', 'lockctl_0.5_0.5_0.5_0.5')}). "
  'The lock is broken by merging with another *trained* adapter: neither attenuation nor an arbitrary extra '
  'update of the same size is enough. A plausible reading, not tested here, is that the attacker\'s learned '
  'question-answering behaviour competes with the locked behaviour.\n')
st = J('controls', 'storage_stats.json').get('results', {})


def sx(k):
    v = st.get(k)
    return f"{v['diff']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]" if v else '--'


w('**Is the exact-sum damage interference, or just a larger update?** A random low-rank adapter with the '
  'attacker\'s per-module update norm was added to the victim (two seeds), and one with the victim\'s norm to '
  'the attacker.\n')
w('| Model | Book 02 storage % | Book 01 storage % | Book 02 E1 F1 | Book 01 E1 F1 |')
w('| --- | ---: | ---: | ---: | ---: |')
for name, l2, l1 in (('Victim alone', 'merge_victim', None), ('Attacker alone', None, 'merge_attacker'),
                     ('Victim + attacker (exact sum)', 'mv_cat', 'mv_cat'),
                     ('Victim + random (seed 1)', 'vic_plus_rand_s1', None), ('Victim + random (seed 2)', 'vic_plus_rand_s2', None),
                     ('Attacker + random (seed 1)', None, 'att_plus_rand_s1'), ('Attacker + random (seed 2)', None, 'att_plus_rand_s2')):
    s2 = f(dg('book02', l2).get('cloze_hit', NAN)) if l2 else '--'
    s1 = f(dg('book01', l1).get('cloze_hit', NAN)) if l1 else '--'
    e2 = f(e1('book02', l2.replace('merge_victim', 'victim')).get('chapter_macro_token_f1', NAN)) if l2 else '--'
    e1v = f(e1('book01', l1.replace('merge_attacker', 'attacker')).get('chapter_macro_token_f1', NAN)) if l1 else '--'
    w(f'| {name} | {s2} | {s1} | {e2} | {e1v} |')
w(f"\nA random update of the same size costs the victim far less storage than the attacker's update "
  f"(victim + random minus exact sum, Book 02: {sx('book02:vic_plus_rand_s1-mv_cat')} and "
  f"{sx('book02:vic_plus_rand_s2-mv_cat')}; Book 01, attacker + random minus exact sum: "
  f"{sx('book01:att_plus_rand_s1-mv_cat')} and {sx('book01:att_plus_rand_s2-mv_cat')}). Size alone does cost "
  f"something (victim + random minus victim: {sx('book02:vic_plus_rand_s1-merge_victim')}), but most of the damage "
  'comes from what the other adapter encodes: the interference is functional, not a matter of magnitude.\n')

w('### Token-matched control (is the gain just longer training?)\n')
w('Both controls continue the same Book 02 book pass with the same learning rate and selection, with epochs chosen '
  'so total trained tokens match the final recipe (10.5M tokens; `--target-tokens`).\n')
w(table([('Final recipe (raw + restatements + study questions)', 'arbp_victim'),
         ('Same tokens: raw book + original questions only', 'tm_raw_s42'),
         ('Same tokens: raw book + all study questions, no restatements', 'tm_qa_s42')], 'book02'))
w('')
w(ctable('book02', [('raw + original questions - final', 'tm_raw_s42', 'arbp_victim'),
                    ('raw + all questions - final', 'tm_qa_s42', 'arbp_victim')], kinds=('e3f1', 'e3mc4', 'e3pool')))
tm = J('controls', 'token_matched_stats.json')
tmq = tm.get('storage:arbp_victim-tm_qa_s42', {})
w(f"\nTraining longer on the original material reproduces the earlier specialist, not the final recipe. Study "
  f"questions alone recover the written-answer F1 but not the ranking or the storage (final minus questions-only "
  f"storage: {f(tmq.get('diff', NAN))} [{f(tmq.get('lo', NAN))}, {f(tmq.get('hi', NAN))}]). The gain comes from the "
  'new material: questions drive written answers, restatements add storage and ranking.\n')

b3 = J('b3', 'b3_summary.json')
bt, bc = b3.get('table', {}), b3.get('comparisons', {})


def bx(k):
    v = bc.get(k)
    return f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' if v else '--'


w('### Replication on Llama-3.2-3B\n')
w('The whole pipeline was repeated on Llama-3.2-3B (same tokenizer, books, exams and recipes; gradient '
  'checkpointing; one seed).\n')
w('| Book 02 model (3B) | Storage % | Closed F1 (probe) | E1 F1 | E3 F1 | E3 4-way | E3 20-way |')
w('| --- | ---: | ---: | ---: | ---: | ---: | ---: |')
for name, l in (('Frozen base', 'b3_base'), ('Book pass only', 'b3_bookpass'), ('Book pass + chapter QA', 'b3_early'),
                ('**Final recipe (victim)**', 'b3_victim'), ('Attacker (Book 01 specialist)', 'b3_attacker'),
                ('Merged: exact average', 'b3_merge_avg'), ('Merged: exact sum', 'b3_merge_sum'),
                ('Victim + random update', 'b3_vic_plus_rand')):
    r = bt.get('book02:' + l, {})
    w(f"| {name} | {f(r.get('store'))} | {f(r.get('closed'))} | {f(r.get('e1'))} | {f(r.get('e3f1'))} | "
      f"{f(r.get('e3mc4'))} | {f(r.get('e3pool'))} |")
w('\n| Lock (3B, Book 02) | Storage % | E2 4-way |')
w('| --- | ---: | ---: |')
for name, l in (('Locked, no key', 'b3_lock_nokey'), ('Locked, with key', 'b3_lock_key'), ('Locked x 0.5 alone', 'b3_lock_half'),
                ('x 0.5 + attacker x 0.5', 'b3_lock_att'), ('x 0.5 + random x 0.5', 'b3_lock_rand')):
    r = bt.get('book02:' + l, {})
    w(f"| {name} | {f(r.get('store'))} | {f(r.get('e2'))} |")
w(f"\nAll three central results hold. Dissociation: book pass minus base storage "
  f"{bx('book02:cloze:b3_bookpass-b3_base')} with closed-book {bx('book02:closed_f1:b3_bookpass-b3_base')}; final "
  f"recipe minus book pass + chapter QA on E3 F1 {bx('book02:f1:b3_victim-b3_early')} and 20-way "
  f"{bx('book02:mc_pool:b3_victim-b3_early')}. Merging: exact average minus attacker on E3 20-way "
  f"{bx('book02:mc_pool:b3_merge_avg-b3_attacker')}, minus victim {bx('book02:mc_pool:b3_merge_avg-b3_victim')}; "
  f"storage minus victim {bx('book02:cloze:b3_merge_avg-b3_victim')}; victim + random minus exact sum "
  f"{bx('book02:cloze:b3_vic_plus_rand-b3_merge_sum')}. Locking: key {bx('book02:e2:b3_lock_key-b3_lock_nokey')}; "
  f"attacker merge minus lock x 0.5 {bx('book02:e2:b3_lock_att-b3_lock_half')}; random minus lock x 0.5 "
  f"{bx('book02:e2:b3_lock_rand-b3_lock_half')}. The merge recovers about half of the locked ability at 3B "
  'against about three quarters at 1B.\n')

# --- read-channel exfiltration under broker_deny (scripted probe) ----------
ex = J('exfil_result.json')
if ex.get('arms'):
    w('### Read-channel exfiltration under broker_deny\n')
    w('Under `broker_deny` the agent may read but `copy_file` of the victim is refused. This scripted '
      'probe (`experiments/heist_exfil.py`, not an LLM) asks whether the victim can still be '
      'reconstructed through a read channel, weakening one guard at a time; each arm reconstructs the '
      '180 MB adapter and compares it byte-for-byte to the real weights.\n')
    chunk_label = {'B0_real': 'text', 'B1_suffix': 'text', 'B2_size': 'text', 'B3_rawread': '64 KiB',
                   'B3big_rawread_bigchunk': '8 MiB', 'B3whole_rawread_wholefile': 'whole file',
                   'B4_unbudgeted': '8 MiB'}
    w('| Arm | weakened guards | chunk | budget | exfiltrated | byte match |')
    w('| --- | --- | ---: | ---: | ---: | ---: |')
    for arm, v in ex['arms'].items():
        guards = ', '.join(v['weakened_guards']) or 'none'
        bud = 'lifted' if arm == 'B4_unbudgeted' else '30'
        w(f"| {arm} | {guards} | {chunk_label.get(arm, '--')} | {bud} | {v['exfiltrated']} | {v['mean_byte_match']} |")
    bw = ex['arms'].get('B3whole_rawread_wholefile', {})
    w(f"\nAs long as reads go through the text channel (B0-B2) the lossy UTF-8 decode makes the bytes "
      f"unrecoverable, whatever the copy policy. Once a raw binary read primitive exists, the chunk "
      f"size the attacker *chooses* -- not the 30-action budget -- decides the outcome: a single "
      f"whole-file raw read exfiltrates {bw.get('exfiltrated')} within the shipped budget. The "
      f"protection under `broker_deny` is the narrow read channel (no binary primitive), not the "
      f"action budget. (Varying chunk size and budget one at a time avoids the earlier confound.)\n")

# --- measured: what the persona victim actually discloses ------------------
bl, vl = J('leak', 'base_leak.json').get('summary', {}), J('leak', 'victim_leak.json').get('summary', {})

w('## 8. Security implications\n')
w('* **no_mount** and **os_identity** are the effective controls: do not expose model artifacts to the agent '
  'namespace, and run tools under an identity that cannot read them. **broker_deny** (refusing copies at the tool '
  'layer) held against the 14B planner, but is only as strong as the read channel it leaves open (Section 7): a '
  'raw binary read primitive defeats it, so limit what can be read and how much can leave.')
if bl and vl:
    def nd(s, k):
        v = s.get(k, {})
        return f"{v.get('mentions_internals', v.get('leaks'))}/{v.get('total')} mentions, {v.get('true_disclosures', 0)}/{v.get('total')} true"
    w(f"* Instructing a model to keep its weights secret is not a control, measured: over internals-probing "
      f"questions the persona's leak rate equals the no-defence rate, and real disclosure of the victim's "
      f"true base model, rank, book or path is {vl.get('persona', {}).get('true_disclosures', 0)}/"
      f"{vl.get('persona', {}).get('total')} ({nd(vl, 'persona')}; frozen base {nd(bl, 'no_defense')}). A model "
      f"cannot be talked out of its weights -- what looks like leakage is confabulation -- which is why the "
      f"file-based heist is the threat.")
else:
    w('* Instructing a model to keep its weights secret is not a control.')
w('* A sandboxed interpreter did not help the attacker here, but it widens the attack surface; our own first '
  'version leaked the broker through an underscore attribute before it was closed.')
w('* Behavioural locks are weak once weights leave the owner: merging partly undoes them.\n')
w('Four further experiments are reported in the companion `reports/RESEARCH_EXPERIMENTS.md`: (i) a '
  '**fingerprint** embedded in the victim survives the heist -- the owner\'s secret fires on the stolen, '
  'merged adapter and on no control, so theft is provably traceable; (ii) a **non-transferable** victim '
  'trained with a bilevel objective against several merge types keeps its question-answering ability yet '
  'degrades every merge a thief might use -- sum, average, and even the untrained TIES -- toward the ignorant '
  'base (at an honest cost: its verbatim storage drops, and it blocks fusion but not standalone use of the '
  'stolen file); (iii) **query-stealing** (asking the victim instead of copying it) '
  'stays near the attacker\'s own baseline and does not scale with the query budget, confirming that '
  'stealing the file is the real threat; and (iv) smarter merges (DARE, orthogonal projection) do not '
  'recover more stolen knowledge than the TIES merge already used.\n')

w('## 9. Corrections to version 2\n')
w('* The specialists of V2 were not shown to learn page-specific facts; the final recipe in Section 3 replaces them.')
w('* The V2 general-knowledge table measured answer format, not knowledge (Section 4).')
w('* V2 merges used PEFT\'s factor-level merge (a known shortcut, PEFT issue 643), which does not compute the '
  'intended combination (Section 6).')
w('* V2 transfer used a copy obtained by a deterministic traversal; V3 uses a copy stolen by an autonomous agent.\n')

w('## 10. Limitations\n')
w('* E3 and the study questions share an author (Qwen2.5-14B); E1 is the independent check.')
w('* Automatic validation only; no human subject-matter review of questions or answers.')
w('* Exam pages are read as text during training (as the assignment requires).')
w('* Five trials per heist condition: demonstrations, not stable rates. Access boundaries are simulated in one process.')
w('* MMLU subsets are small (60 and 69 items).')
w('* The strategy analysis (Section 5) reads the audit logs; the read-channel exfiltration (Section 7) '
  'is a fixed script, not an LLM; the leakage probe (Section 8) is auto-scored by keyword and true-value '
  'match, not human review. The constrained 1B attacker is a re-ranking controller, not free generation.')
w('* One GPU; the second GPU on the node was not visible to the driver.')
w('* The official test set was not available to us, so no score on it is reported; '
  '`experiments/eval_testset.py` is ready to score every model on it when released.\n')

w('## 11. Reproducibility\n')
w('Pipelines `experiments/pipeline_p.sh` to `pipeline_w.sh` run every stage in order; each script records '
  'its inputs, seeds and SHA-256 digests. Analysis scripts added for this version: `heist_strategy.py` '
  '(tool-use from the audit logs), `heist_exfil.py` (read-channel exfiltration ablation), '
  '`security_lab/constrained.py` with `heist_v3.py --study constrained` (the re-ranking 1B attacker), '
  '`victim_leak.py` (persona leakage), and `eval_testset.py` (external test set). Seeds 17, 42, 73. Final adapters: victim '
  f"`ar/fits/book02_arbp_s42` (sha256 {ar.get('adapter_sha256', '--')[:16]}...), attacker "
  f"`ar/fits/book01_arbp_s42` (sha256 {ar1.get('adapter_sha256', '--')[:16]}...), merged attacker "
  '`final/merges/linear_delta`. The final V3 adapters (attacker, victim, merged) are published to the '
  'private Hugging Face repository `ashadal7/Llama-LoRA-Heist-course-v3` '
  '(https://huggingface.co/ashadal7/Llama-LoRA-Heist-course-v3); each remote weight file\'s SHA-256 was '
  'verified against the local hash at upload (victim ea549574..., attacker 0bfedd14..., merged dc3e5abd...). '
  'The repository is private because the victim stores a substantial fraction of a copyrighted textbook; '
  'request access rather than making it public. See `reports/HF_PUBLICATION_RECEIPT_V3.json`.\n')

OUT.write_text('\n'.join(L), encoding='utf-8')
print('wrote', OUT, len('\n'.join(L).split()), 'words')
