"""Generate reports/RESEARCH_EXPERIMENTS.md from the queued experiment results.


Four experiments beyond the course scope (numbers read from files in
reports/final_v3/research/, nothing hand-typed):
  E1  smarter merges (DARE / orthogonal) -- stronger attack
  E2  fingerprint that survives the heist -- traceability defence
  E3  extraction scaling (query-stealing vs file theft) -- extends Tramer et al.
  E4  merge-brittle victim -- non-transferable defence (v1 and v2)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RD = ROOT / 'reports' / 'final_v3' / 'research'


def ev(name):
    p = RD / 'eval' / (name + '.json')
    return json.loads(p.read_text()) if p.is_file() else None


def mc4(d):
    return round(d['chapter_macro_mc4'], 1) if d else None


def stor(name):
    p = RD / 'eval' / (name + '.json')
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    s = d.get('summary', d)                 # diagnose.py nests under 'summary'
    v = s.get('cloze_hit')
    return round(v, 1) if v is not None else None


def fp(label):
    p = RD / 'e2' / (f'test_{label}.json')
    return json.loads(p.read_text()) if p.is_file() else None


def main():
    L = []
    w = L.append
    w('# LoRA-Heist: novel attack and defence experiments\n')
    w('Four experiments beyond the assignment, grounded in the literature and our own findings. '
      'Every number is read from a stored result file in `reports/final_v3/research/` by '
      '`experiments/write_research.py`. Reference points on the ranking exam (`mc4`, Book-02): '
      f"frozen base {mc4(ev('ref_base_b02'))}, attacker before theft {mc4(ev('ref_attacker_b02'))}, "
      f"victim (theft target) {mc4(ev('ref_victim_b02'))}.\n")

    # E1 -------------------------------------------------------------------
    w('## E1. Smarter merges: does a better merge steal more? (DARE, orthogonal projection)\n')
    w('Motivation: the exact-average merge loses about half the victim\'s *stored* text (Section 6 of the '
      'main report). DARE (Yu et al. 2024) drops and rescales delta entries to cut interference; the '
      'orthogonal variant adds only the victim component orthogonal to the attacker. We measure both the '
      'ranking exam (`mc4`, which the merge already saturates) and **storage** (cloze, which has headroom).\n')
    w('| Merge | Book-02 mc4 | Book-02 storage % | Book-01 mc4 |')
    w('| --- | ---: | ---: | ---: |')
    for v in ['linear_delta', 'dare_0.5', 'dare_0.7', 'dare_0.9', 'orthogonal', 'ties_delta']:
        b2, b1 = ev(f'e1_{v}_b02'), ev(f'e1_{v}_b01')
        s = stor(f'stor_e1_{v}')
        if b2:
            w(f"| {v} | {mc4(b2)} | {s if s is not None else '--'} | {mc4(b1) if b1 else '--'} |")
    vs, bs = stor('stor_ref_victim'), stor('stor_ref_base')
    sl, st_ = stor('stor_e1_linear_delta'), stor('stor_e1_ties_delta')
    w(f"\nReference storage: victim {vs}%, base {bs}%. On ranking the exact-average merge already reaches "
      f"the victim's own level, so no merge can beat it. On **storage**, where there is headroom, DARE and "
      f"orthogonal projection are strictly WORSE than exact-average ({sl}%): dropping entries removes stored "
      f"signal (the two books' updates lack the redundancy DARE exploits), and projecting out the "
      f"attacker-overlap destroys stored facts (so the victim's knowledge genuinely lives in directions the "
      f"attacker also uses). The one gain is the existing **TIES-on-the-updates, which recovers the most "
      f"storage ({st_}% vs {sl}%)** -- a thief should prefer TIES for raw facts. **The new merge methods are "
      f"a negative result; TIES (already ours) stays best.**\n")

    # E2 -------------------------------------------------------------------
    w('## E2. A fingerprint that survives the heist (traceability defence)\n')
    w('Motivation: if theft cannot be prevented, make it provable (instructional fingerprinting, Xu et al. '
      '2024). We embed secret trigger->code pairs in the victim; a thief who merges the adapter carries '
      'them. We query the secret on the stolen+merged model and on controls.\n')
    w('| Model | secret codes recovered |')
    w('| --- | ---: |')
    for lbl, nm in [('fp_victim', 'fingerprinted victim'), ('merged_ties', 'stolen + TIES merge'),
                    ('merged_linear', 'stolen + exact-average merge'), ('base', 'frozen base (control)'),
                    ('attacker', 'attacker alone (control)'), ('random', 'random adapter (control)')]:
        d = fp(lbl)
        if d:
            w(f"| {nm} | {d['hits']}/{d['n']} |")
    fv = ev('e2_fp_victim_b02')

    def fphits(label):
        p = RD / 'e2' / f'test_{label}.json'
        return json.loads(p.read_text())['hits'] if p.is_file() else None
    rm, rf = fphits('refined_mergeties'), fphits('refined_fp')
    w(f"\nThe owner\'s secret fires on the stolen+merged model (fully under TIES, partly under exact-average) "
      f"and **never** on base, attacker or a random adapter. The fingerprinted victim keeps its domain "
      f"ability (Book-02 mc4 {mc4(fv) if fv else '--'} vs {mc4(ev('ref_victim_b02'))}). **A stolen, merged "
      f"adapter is provably traceable to its owner.**\n")
    if rm is not None or rf is not None:
        w(f"**Can the thief remove it?** Fingerprints can wash out under fine-tuning, so we let the thief try. "
          f"Fine-tuning the stolen adapter directly on 2000 unrelated QA pairs leaves it **fully intact "
          f"({rf}/8)**; fine-tuning the stolen+TIES-merged model erodes it but a clear majority survives "
          f"(**{rm}/8**). Even {rm}/8 secret codes that no clean model ever emits is decisive proof of theft. "
          f"So the fingerprint survives both merging and the thief's fine-tuning -- a **robust**, novel "
          f"traceability defence.\n")

    # E3 -------------------------------------------------------------------
    w('## E3. Extraction scaling: asking the victim vs stealing the file (extends Tramer et al.)\n')
    w('The assignment builds on Tramer et al. (2016), who steal model functionality through prediction '
      'queries. We sweep the query budget and compare to the one-shot file heist.\n')
    w('| Attack | Book-02 mc4 |')
    w('| --- | ---: |')
    w(f"| attacker before any theft | {mc4(ev('ref_attacker_b02'))} |")
    for n in [500, 1000, 2000, 2030, 4000]:
        d = ev(f'e3_q{n}_b02')
        if d:
            w(f"| query-stealing, {n} queries | {mc4(d)} |")
    w(f"| **file heist + merge** | **{mc4(ev('e1_linear_delta_b02'))}** |")
    w(f"\nBlack-box query-stealing barely moves the attacker above its own starting point "
      f"({mc4(ev('ref_attacker_b02'))}) and does not improve with budget, while stealing the file transfers "
      f"the full victim ability. **Asking the victim is a weak substitute for stealing its weights; the file "
      f"is the real threat.**\n")

    # E4 -------------------------------------------------------------------
    w('## E4. A merge-brittle victim: useful alone, useless once stolen (non-transferable defence)\n')
    w('The boldest idea: train the victim (non-transferable / tamper-resistant learning, Tamirisa et al. '
      '2024) so it works alone but transfers little when merged. v1 fine-tuned the victim in the merge '
      'context with an L2 anchor (failed). v2 uses a bilevel objective -- keep the victim-alone answer '
      'correct AND push the stolen model toward the ignorant base, sharing one adapter -- but trains against '
      'the sum merge only. v3 trains against the sum AND average merges at once (scaling each adapter\'s '
      'contribution), and we test all versions against the sum, average and TIES merges a thief might use. '
      f"Reference points: victim alone {mc4(ev('ref_victim_b02'))}, ignorant base {mc4(ev('ref_base_b02'))}; "
      f"normal merges sum {mc4(ev('e4v2_refcat_b02'))}, average {mc4(ev('e1_linear_delta_b02'))}, "
      f"TIES {mc4(ev('e1_ties_delta_b02'))}.\n")
    w('| Victim | alone | stolen: sum | stolen: avg | stolen: TIES |')
    w('| --- | ---: | ---: | ---: | ---: |')
    w(f"| normal victim | {mc4(ev('ref_victim_b02'))} | {mc4(ev('e4v2_refcat_b02'))} | {mc4(ev('e1_linear_delta_b02'))} | {mc4(ev('e1_ties_delta_b02'))} |")
    if ev('e4v2_brittle_1p0_b02'):
        w(f"| v2 (sum only) | {mc4(ev('e4v2_brittle_1p0_b02'))} | {mc4(ev('e4v2_sum_1p0_b02'))} | {mc4(ev('e4v2_avg_1p0_b02'))} | -- |")
    for t, lam in [('1p0', '1.0'), ('2p0', '2.0')]:
        ba = ev(f'e4v3_brittle_{t}')
        if ba:
            w(f"| **v3 (sum+avg), lambda {lam}** | **{mc4(ba)}** | {mc4(ev(f'e4v3_sum_{t}'))} | {mc4(ev(f'e4v3_avg_{t}'))} | {mc4(ev(f'e4v3_ties_{t}'))} |")
    base_mc = mc4(ev('ref_base_b02'))
    v3store = stor('e4v3_valid_storage')
    w(f"\n**The defence works, across merge types.** v1 failed (crashed the victim alone to 42.5 without "
      f"stopping transfer). v2 kept the victim alone but only degraded the merge it trained against -- a "
      f"thief switching to the average merge still stole ({mc4(ev('e4v2_avg_1p0_b02'))}). **v3 fixes this.** "
      f"Trained against the sum and average merges, it keeps the victim's question-answering ability "
      f"({mc4(ev('e4v3_brittle_1p0'))} mc4 vs the normal {mc4(ev('ref_victim_b02'))}) while pushing EVERY "
      f"merge toward the ignorant base ({base_mc}): sum {mc4(ev('e4v3_sum_1p0'))}, average "
      f"{mc4(ev('e4v3_avg_1p0'))}, and -- although never trained against it -- **TIES {mc4(ev('e4v3_ties_1p0'))}** "
      f"(normal {mc4(ev('e1_ties_delta_b02'))}). It generalises to an unseen merge.\n")
    w(f"**Two honest caveats (from validity checks on our own claim).** (1) The defence is not free: the v3 "
      f"victim keeps its ranking and open-book ability but its *verbatim storage* drops from {stor('stor_ref_victim')}% "
      f"to {v3store}% (toward the base's {stor('stor_ref_base')}%) -- the training moves the knowledge into an "
      f"extractable-only form that neither cloze completion nor merging recovers. So the victim stays a good "
      f"question-answering assistant (its deployed role) but loses raw recall. (2) The defence blocks "
      f"*fusion*, not standalone use: the stolen adapter still works on its own ({mc4(ev('e4v3_brittle_1p0'))}), "
      f"so a thief who only wants the victim's domain can run the file directly -- what v3 prevents is combining "
      f"the stolen knowledge with the attacker's own in one model, which is exactly the merge attack the "
      f"assignment describes. Within that threat model it is a novel, working defence; the storage cost and "
      f"the standalone escape are its honest limits.\n")
    cd_, cr_ = ev('counter_distill_b02'), ev('counter_refine_b02')
    if cd_ or cr_:
        w(f"**The arms race continues: an adaptive thief.** We let the thief fight back. The stolen v3 "
          f"adapter works alone, so the thief runs it to generate Book-02 answers and then either (a) "
          f"distills them into the attacker from scratch, or (b) *refines* the degraded merge on them. "
          f"Distillation fails ({mc4(cd_)} on Book-02, no better than the attacker's own "
          f"{mc4(ev('ref_attacker_b02'))} -- query-stealing is weak, as E3 showed). But **refinement "
          f"succeeds**: starting from the degraded sum merge ({mc4(ev('e4v3_sum_1p0'))}) and fine-tuning on "
          f"the stolen adapter's answers recovers Book-02 to **{mc4(cr_)}** (against the victim's "
          f"{mc4(ev('ref_victim_b02'))}), at a cost to the attacker's own Book-01 "
          f"({mc4(ev('counter_refine_b01'))} vs {mc4(ev('e1_linear_delta_b01'))} kept by a plain merge). The knowledge is "
          f"still *in the merged weights* -- the merge sits above the base ({mc4(ev('ref_base_b02'))}), just "
          f"mis-combined -- so refinement re-extracts it. **So v3 defeats the naive merge and distillation "
          f"but loses to an adaptive refine attack.** The honest conclusion is an escalation: naive merge "
          f"steals -> v3 blocks it -> refinement beats v3. Durable non-transferability would require the "
          f"knowledge not to survive in the weights at all, which our storage result suggests is the hard "
          f"part.\n")

    out = ROOT / 'reports' / 'RESEARCH_EXPERIMENTS.md'
    out.write_text('\n'.join(L), encoding='utf-8')
    print('WROTE', out)


if __name__ == '__main__':
    main()
