"""Recompute released policy decisions, deployment utility, and primary inference.

This is a deterministic replay of released correctness arrays. It performs no
training, decoding, API requests, or selection of new cohorts.
"""
from pathlib import Path
from fractions import Fraction
from datetime import datetime, timezone
import csv
import html
import json
import sys

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hybridcert import critical, endpoint_audit
from cohort_statistics import cohort_t, holm, conditional_hoeffding


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def replay(a, budget, cutoff):
    """Select using S only, then audit using S/F only. T is not an argument."""
    winners = a['s_parent'].sum(axis=2).argmax(axis=1)
    selected = a['s_parent'][np.arange(len(winners)), winners]
    actions, costs = [], []
    for ps, cs, fp, fc in zip(selected, a['s_child'], a['f_parent'], a['f_child']):
        nf = (budget-256)//2
        rules = {
            'HybridCertified': endpoint_audit(ps, cs, fp, fc, nf),
            'FreshUnconditional': endpoint_audit([], [], fp, fc, budget//2, cutoff),
            'FreshExact': endpoint_audit([], [], fp, fc, budget//2),
        }
        difference = np.r_[cs-ps, fc[:nf]-fp[:nf]]
        mean, variance = float(difference.mean()), float(difference.var(ddof=1))
        z_accept = mean/np.sqrt(variance/len(difference)) >= norm.isf(.05) if variance else mean > 0
        decision = {name: r['accept'] for name, r in rules.items()}
        decision.update(NaiveReuse_Mean=mean > 0, NaiveReuse_Z05=bool(z_accept), AlwaysUpdate=True, NoUpdate=False)
        fresh_difference = fc-fp
        repairs, discordant = int((fresh_difference > 0).sum()), int((fresh_difference != 0).sum())
        decision['FreshExact256'] = bool(repairs >= critical(256)[discordant])
        actions.append(decision)
        costs.append({name:r['used'] for name,r in rules.items()})
    return actions, costs


def main():
    facts = json.loads((ROOT/'data/paper_facts_verified.json').read_text())
    rows, summaries, adjustments = [], {}, []
    checks = dict(cohorts=0, policy_decisions=0, certificate_actions_and_costs=0, contrasts=0)
    for kind, filename in [('inflection', 'v2_released_compact.npz'), ('banking', 'banking77_released_compact.npz')]:
        with np.load(ROOT/'data'/filename, allow_pickle=False) as source:
            a = {key:source[key] for key in source.files}
        n = len(a['cohort_ids'])
        assert n == (64 if kind == 'inflection' else 48)
        assert len(set(a['cohort_ids'])) == n
        assert a['s_parent'].shape == (n,3,256)
        assert all(a[k].shape == (n,256) for k in ['s_child','f_parent','f_child'])
        assert a['t_parent'].shape == a['t_child'].shape == (n,2048)
        for key in ['s_parent','s_child','f_parent','f_child','t_parent','t_child','actions']:
            assert np.isin(a[key], [0, 1]).all(), key
            a[key] = a[key].astype(np.int8)
        checks['cohorts'] += n
        budgets = [334] if kind == 'inflection' else a['budgets'].tolist()
        for budget in budgets:
            cutoff = Fraction(57, 1000) if kind == 'inflection' else Fraction(facts['banking77_certificates']['F'+str(budget//2)]['cutoff'])
            # Exclude independent test outcomes at the policy boundary.
            actions, costs = replay({k:a[k] for k in ['s_parent','s_child','f_parent','f_child']}, budget, cutoff)
            names = a['policy_names'].tolist()
            expected_actions = a['actions'] if kind == 'inflection' else a['actions'][:,budgets.index(budget)]
            normalized = [name.replace('167','') for name in names]
            actual_actions = np.array([[r[name] for name in normalized] for r in actions], dtype=int)
            np.testing.assert_array_equal(actual_actions, expected_actions)
            checks['policy_decisions'] += actual_actions.size
            parent_accuracy = a['t_parent'].mean(axis=1)
            gain = (a['t_child']-a['t_parent']).mean(axis=1)
            cohort_sources = facts['v2_pooled' if kind == 'inflection' else 'banking77']['cohorts']
            for i, cohort in enumerate(cohort_sources):
                assert cohort['cohort_id'] == str(a['cohort_ids'][i])
                original = cohort['policies'] if kind == 'inflection' else cohort['budgets'][str(budget)]
                for name in ['HybridCertified','FreshUnconditional','FreshExact']:
                    source_name = name+'167' if kind == 'inflection' and name.startswith('Fresh') else name
                    assert actions[i][name] == original[source_name]['accept']
                    assert costs[i][name] == original[source_name]['incremental_endpoint_evals']
                    checks['certificate_actions_and_costs'] += 1
            groups = [('v2_pooled',np.ones(n,bool)), ('v2_qwen',a.get('model_tags') == 'qwen3_8b'), ('v2_mistral',a.get('model_tags') == 'mistral7b')] if kind == 'inflection' else [('banking77_'+str(budget),np.ones(n,bool))]
            for key, mask in groups:
                s = facts[key] if kind == 'inflection' else facts['banking77']['budgets'][str(budget)]
                policy_rows = []
                for j, name in enumerate(names):
                    values = actual_actions[mask,j]*gain[mask]
                    stats = cohort_t(values)
                    expected = s['policies'][name]
                    same(stats['estimate'], expected['gain_over_no_update'])
                    same(stats['ci95'], expected['gain_unstratified_t' if kind == 'inflection' else 'gain_cohort_t']['ci95'])
                    accuracy = float(np.mean(parent_accuracy[mask]+values))
                    same(accuracy, expected['deployment_accuracy'])
                    accepted = int(actual_actions[mask,j].sum())
                    assert accepted == expected['accepted']
                    saved = float(np.mean([budget-costs[i][normalized[j]] for i in np.flatnonzero(mask)])) if normalized[j] in costs[0] else None
                    row = dict(study=key, budget=budget, n=int(mask.sum()), policy=name, accepted=accepted,
                               accuracy=accuracy, gain=stats['estimate'], ci95=stats['ci95'], mean_virtual_calls_saved=saved)
                    rows.append(row); policy_rows.append(row)
                contrasts = []
                expected_contrasts = s['primary_contrasts' if kind == 'inflection' else 'contrasts']
                for comparator, expected in expected_contrasts.items():
                    action_difference = actual_actions[mask,names.index('HybridCertified')]-actual_actions[mask,names.index(comparator)]
                    values = action_difference*gain[mask]
                    stats = cohort_t(values)
                    for field in ['estimate','ci95','p_one_sided_greater','p_two_sided']:
                        same(stats[field], expected['primary_cohort_t'][field])
                    bound = conditional_hoeffding(values,action_difference,family_size=12 if kind=='inflection' else 4)
                    same(bound['simultaneous_ci95'],expected['conditional_hoeffding']['simultaneous_ci95'])
                    item = dict(comparator=comparator, **stats, conditional_hoeffding=bound)
                    contrasts.append(item); checks['contrasts'] += 1
                summaries[key] = dict(n=int(mask.sum()), budget=budget, policies=policy_rows, contrasts=contrasts)
                if kind == 'inflection':
                    adjustments.extend(zip(contrasts, expected_contrasts.values()))
                elif budget in [256,334]:
                    adjust(list(zip(contrasts,expected_contrasts.values())), 'holm4')
    adjust(adjustments, 'holm12_global')
    result = dict(status='PASS', generated_utc=datetime.now(timezone.utc).isoformat(),
                  scope='Deterministic offline reproduction of released cohorts; no new experiment or model calls',
                  checks=checks, studies=summaries)
    output = ROOT/'results'; output.mkdir(exist_ok=True)
    (output/'reproduction.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    with (output/'policy_results.csv').open('w',newline='') as stream:
        writer=csv.writer(stream); writer.writerow(['study','budget','n','policy','accepted','accuracy','gain','ci95_low','ci95_high','mean_virtual_calls_saved'])
        for r in rows:writer.writerow([r['study'],r['budget'],r['n'],r['policy'],r['accepted'],r['accuracy'],r['gain'],*r['ci95'],r['mean_virtual_calls_saved']])
    body = '<h1>Released-data reproduction</h1><p>All stored decisions, audit costs, cohort intervals, primary contrasts and prespecified Holm adjustments checked here agree with the final manuscript evidence. No models were trained or queried.</p>'
    body += '<h2>Machine-readable handoff</h2><pre>'+html.escape(json.dumps({k:v for k,v in result.items() if k!='studies'},indent=2))+'</pre>'
    body += '<p>The inflection primary budget is 334; Banking77 uses separate primary/secondary Holm-4 families at 256/334. Other Banking77 budgets are descriptive. Cohort t inference is approximate. Zero observed harmful accepts does not prove Type-I control. Query savings are virtual endpoint calls, not GPU time. Historical cohorts and model training are outside this replay.</p>'
    body += '<h2>Full computed evidence</h2><pre>'+html.escape(json.dumps(summaries,indent=2))+'</pre>'
    (output/'reproduction.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Released-data reproduction</title><style>body{max-width:1000px;margin:40px auto;padding:0 20px;font:16px/1.6 system-ui;color:#203035}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f7f5;padding:20px;font-size:13px}</style>'+body+'</html>')
    print(json.dumps(dict(status='PASS',**checks)))


def adjust(pairs, family):
    for field in ['p_one_sided_greater','p_two_sided']:
        adjusted = holm([item[field] for item,_ in pairs])
        for (item, expected), value in zip(pairs,adjusted):
            same(value,expected['primary_cohort_t'][field+'_'+family])
            item[field+'_'+family] = value


if __name__ == '__main__':
    main()
