"""Refresh the static project-page data from the released evidence."""
from pathlib import Path
import csv, json
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'website'
facts = json.loads((ROOT/'data/paper_facts_verified.json').read_text())
ph = np.load(ROOT/'data/phase_diagram_arrays.npz', allow_pickle=False)
names = dict(HybridCertified='HybridCertified', FreshUnconditional='FreshUncond', FreshExact='FreshExact',
             NaiveReuse_Z05='Naive-Z', NaiveReuse_Mean='Naive-Mean', AlwaysUpdate='AlwaysUpdate', NoUpdate='NoUpdate')
colors = ['#007288','#D55E00','#6A3D9A','#C88A00','#5A6570','#222222','#859296']

def study(s, title, budget, kind, note):
    policies=[]
    for (key,label),color in zip(names.items(),colors):
        sourcekey=key+'167' if kind=='inflection' and key in ['FreshUnconditional','FreshExact'] else key
        r=s['policies'][sourcekey]
        t=r['gain_unstratified_t' if kind=='inflection' else 'gain_cohort_t']
        savings=(r.get('virtual_saved_vs_full_endpoint') if kind=='inflection' else r.get('certificate',{}).get('mean_saved'))
        certified=key in ['HybridCertified','FreshUnconditional','FreshExact']
        heuristic=key in ['NaiveReuse_Z05','NaiveReuse_Mean']
        if heuristic: savings=0.0  # These frozen policies consume the full audit budget.
        elif not certified: savings=None  # No-audit baselines have no audit to curtail.
        policies.append(dict(key=key,label=label,color=color,accepted=r['accepted'],gain=100*r['gain_over_no_update'],
            accuracy=100*r['deployment_accuracy'],ci=[100*v for v in t['ci95']],saved=savings,
            tier='certified' if certified else 'heuristic' if heuristic else 'baseline',
            valid=True if certified else None if key=='NoUpdate' else False,
            g1={k:r['rates_by_subset']['G1'][k] for k in ['accepted','denominator']},
            g2={k:r['rates_by_subset']['G2a_G2b'][k] for k in ['accepted','denominator']}))
    contrasts={}
    for comparator,r in s['primary_contrasts' if kind=='inflection' else 'contrasts'].items():
        t=r['primary_cohort_t'];key=comparator.replace('167','')
        suffix='holm12_global' if kind=='inflection' else 'holm4'
        contrasts[key]=dict(gain=100*t['estimate'],ci=[100*v for v in t['ci95']],
            p_one=t['p_one_sided_greater_'+suffix],p_two=t['p_two_sided_'+suffix])
    return dict(title=title,n=s['n'],budget=budget,kind=kind,note=note,policies=policies,contrasts=contrasts)

studies={
 'bank256':study(facts['banking77']['budgets']['256'],'Banking77-Mixed',256,'banking','Primary prospective result · 48 Qwen3-8B cohorts · separate Holm family of 4 contrasts'),
 'mixed':study(facts['v2_pooled'],'SIGMORPHON-Mixed',334,'inflection','Primary prospective result · 40 Qwen3-8B + 24 Mistral-7B cohorts · Holm family of 12 contrasts'),
 'qwen':study(facts['v2_qwen'],'SIGMORPHON · Qwen3-8B',334,'inflection','Prospective family subgroup · part of the same Holm-12 family'),
 'mistral':study(facts['v2_mistral'],'SIGMORPHON · Mistral-7B',334,'inflection','Prospective family subgroup · part of the same Holm-12 family'),
 'bank334':study(facts['banking77']['budgets']['334'],'Banking77-Mixed',334,'banking','Prespecified secondary budget · Qwen3-8B · separate Holm family of 4 contrasts')}

groups=[
 ('Mechanism',[('fig_mech_synthetic','Synthetic linear systems'),('fig_mech_agnews','AG News')]),
 ('Banking77',[('fig_b77_acceptance','Recipe acceptance'),('fig_b77_budget_sweep','Budget sweep'),('fig_b77_cert_savings','Certificate savings')]),
 ('Inflection',[('fig_inflect_accept_g2','Degrading recipes'),('fig_inflect_accept_g1','Beneficial recipe'),('fig_inflect_net_gain','Net deployment gain')]),
 ('Power',[('fig_phase_b256','Power map · B = 256'),('fig_phase_b334','Power map · B = 334'),('fig_crossover_accept','Acceptance crossover'),('fig_crossover_utility','Utility crossover')]),
 ('Null & savings',[('fig_null_size_boundary','Known-null boundary'),('fig_certificate_savings','Virtual queries saved')]),
 ('Appendix',[('fig_app_frontier_allowed','Allowed-budget frontier'),('fig_app_frontier_consumed','Consumed-budget frontier'),('fig_app_safety_utility','Synthetic safety and utility'),('fig_app_mc_null_z_05','Null stress · d = 0.05'),('fig_app_mc_null_z_22','Null stress · d = 0.22'),('fig_app_mc_power_22','Beneficial stress · d = 0.22')])]
captions=json.loads((ROOT/'data/figure_captions.json').read_text())
figures=[]
for group,items in groups:
    for stem,title in items:
        assert all((OUT/'assets/figures'/(stem+'.'+ext)).is_file() for ext in ['pdf','png'])
        figure_number={'Mechanism':2,'Banking77':3,'Inflection':4}.get(group)
        figures.append(dict(id=stem,title=title,group=group,caption=captions[stem],paper_figure=figure_number))
phase=dict(gain=(ph['gain']*100).tolist(),drag=(ph['drag']*100).tolist(),
           maps={str(b):(ph['map'+str(b)]*100).tolist() for b in [256,334]},discordance=.22,
           scope='Exact binomial sums for an iid mean-shift surrogate; not the exact selected joint law.')
data=dict(title='When the Winner’s Curse Protects: Exact Update Audits After LLM Model Selection',
    authors=['Qianyi Chen','Bo Li'],source='arXiv:2611.41071v1 and its reviewed evidence bundle',
    paper={'arxiv_id': '2611.41071', 'version': 'v1', 'submitted': '2026-11-30', 'url': 'https://arxiv.org/abs/2611.41071', 'pdf_url': 'https://arxiv.org/pdf/2611.41071', 'html_url': 'https://arxiv.org/html/2611.41071v1', 'doi': '10.48550/arXiv.2611.41071'},
    studies=studies,phase=phase,figures=figures,
    operating_points=[dict(label=r['dataset'],gain=100*r['gain']['mean'],drag=100*r['positive_selection_drag']['mean'])
                      for r in facts['audit']['groups'] if r['dataset'] in ['Morphology48','Winner64','v2 Qwen3-8B G1','v2 Mistral-7B G1','Banking77 G1']])

# Descriptive contexts are derived from the same released arrays as the paper.
# The oracle chooses per cohort using realized independent-test mean gains.
agreement=[]
for filename,keys in [('v2_released_compact.npz',['mixed','qwen','mistral']),
                      ('banking77_released_compact.npz',['bank256','bank334'])]:
    with np.load(ROOT/'data'/filename,allow_pickle=False) as arrays:
        gains=100*(arrays['t_child'].astype(float).mean(1)-arrays['t_parent'].astype(float).mean(1))
        parents=arrays['s_parent']
        pair_agreement=np.stack([parents[:,i]==parents[:,j] for i,j in [(0,1),(0,2),(1,2)]],1).mean((1,2))
        for key in keys:
            mask=np.ones(len(gains),dtype=bool)
            if key in ['qwen','mistral']:mask=arrays['model_tags']=={'qwen':'qwen3_8b','mistral':'mistral7b'}[key]
            s=studies[key];assert int(mask.sum())==s['n']
            oracle=float(np.maximum(gains[mask],0).mean())
            h=next(p for p in s['policies'] if p['key']=='HybridCertified')
            au=next(p for p in s['policies'] if p['key']=='AlwaysUpdate')
            fresh=next(p for p in s['policies'] if p['key']=='FreshUnconditional')
            assert abs(float(gains[mask].mean())-au['gain'])<1e-10
            s['oracle']=dict(gain=oracle,always_gain=au['gain'],hybrid_gain=h['gain'],
                headroom=oracle-au['gain'],captured_over_always=(h['gain']-au['gain'])/(oracle-au['gain']),
                captured_over_no_update=h['gain']/oracle,saved_ratio=h['saved']/fresh['saved'],
                scope='Post-hoc hindsight benchmark based on realized independent-test cohort means; not a deployable policy or population ceiling.')
            if key in ['qwen','mistral','bank256']:
                agreement.append(dict(study=key,mean_pairwise_binary_agreement=float(pair_agreement[mask].mean())))

historical=[c for c in facts['audit']['cohorts'] if c['study'] in ['Morphology48','Winner64']]
assert len(historical)==112
contrasts=np.array([(c['hybrid_action']-c['fresh_action'])*c['gain']*100 for c in historical])
mean=float(contrasts.mean());half=float(student_t.ppf(.975,len(contrasts)-1)*contrasts.std(ddof=1)/np.sqrt(len(contrasts)))
historical_summary=dict(n=112,hybrid_accepted=sum(c['hybrid_action'] for c in historical),
    fresh_accepted=sum(c['fresh_action'] for c in historical),gain=mean,ci=[mean-half,mean+half],
    oracle_gain=float(np.mean([max(c['gain'],0)*100 for c in historical])),
    scope='Retrospective; original token/recovery caps retained; SIGMORPHON-I fresh comparator strengthened post-hoc; ordinary cohort t interval.')
null_bounds=[dict(n=r['n'],policy=r['policy'],upper=100*r['certified_supremum']['upper'])
             for r in facts['null_exact']['rows'] if 'certified_supremum' in r]
with np.load(ROOT/'data/null_exact_grid.npz',allow_pickle=False) as grid:
    mean_null=np.concatenate([grid[f'{n}_NaiveReuse_Mean_0.0'] for n in [256,295]])
    naive_mean_range=[float(mean_null.min()*100),float(mean_null.max()*100)]
bank_savings=[]
for regime,label in [(None,'All 48 cohorts'),('G2a','Support-shift forgetting (G2a)'),('G2b','Small-batch overfitting (G2b)')]:
    cohorts=[c for c in facts['banking77']['cohorts'] if regime is None or c['regime']==regime]
    h=float(np.mean([c['budgets']['256']['HybridCertified']['endpoint_evals_saved'] for c in cohorts]))
    fu=float(np.mean([c['budgets']['256']['FreshUnconditional']['endpoint_evals_saved'] for c in cohorts]))
    bank_savings.append(dict(label=label,n=len(cohorts),hybrid=h,fresh=fu,skipped_percent=100*h/256,ratio=h/fu))
data['evidence']=dict(candidate_agreement=agreement,historical=historical_summary,
    null_bounds=null_bounds,naive_mean_null_grid_range=naive_mean_range,bank_savings=bank_savings,
    provenance='Released compact arrays and paper_facts_verified.json; descriptive oracle and agreement summaries; no new rollouts.')
assert round(studies['bank256']['oracle']['captured_over_always']*100,1)==97.1
assert round(studies['mixed']['oracle']['captured_over_always']*100,1)==71.6
assert historical_summary['hybrid_accepted']==99 and historical_summary['fresh_accepted']==86
assert len(figures)==20 and len(phase['maps']['256'])==81
assert studies['mixed']['policies'][0]['g2']==dict(accepted=1,denominator=32)
assert studies['bank256']['policies'][0]['g2']==dict(accepted=0,denominator=24)
assert round(studies['mixed']['contrasts']['FreshUnconditional']['gain'],2)==-.22
assert round(studies['bank256']['contrasts']['AlwaysUpdate']['gain'],2)==16.80
(OUT/'data').mkdir(exist_ok=True)
payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False)
assert '/Users/' not in payload and 'tinker://' not in payload
(OUT/'data/study-data.json').write_text(payload)
(OUT/'data/study-data.js').write_text('window.WINNER_DATA='+payload+';\n')
with (OUT/'data/policy-results.csv').open('w',newline='') as handle:
    writer=csv.writer(handle,lineterminator='\n')
    writer.writerow(['study','budget','cohorts','policy','validity_tier','finite_sample_5pct_valid','accuracy_percent','gain_pp','ci95_low_pp','ci95_high_pp','G1_accepted','G1_total','G2_accepted','G2_total','mean_virtual_calls_saved'])
    for study_key,s in studies.items():
        for p in s['policies']:
            writer.writerow([study_key,s['budget'],s['n'],p['label'],p['tier'],p['valid'],p['accuracy'],p['gain'],*p['ci'],p['g1']['accepted'],p['g1']['denominator'],p['g2']['accepted'],p['g2']['denominator'],p['saved']])
print(json.dumps(dict(studies=len(studies),figures=len(figures),phase_cells=2*81*151,source_data_modified=False)))
