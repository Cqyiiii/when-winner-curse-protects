"""Regenerate the twenty final manuscript panels from released evidence."""
from pathlib import Path
from datetime import datetime, timezone
import os, json, csv, platform, subprocess, re
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'winner-curse-mpl'))
import numpy as np
from scipy.stats import t, beta
import matplotlib
matplotlib.use('pgf')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.text import Text

P = Path(__file__).resolve().parents[1]
D = P/'data'
O = P/'results/figures'
F = json.loads((D/'paper_facts_verified.json').read_text())
PH = np.load(D/'phase_diagram_arrays.npz')
NG = np.load(D/'null_exact_grid.npz')
CSV = {n: list(csv.DictReader((D/'csv'/n).open())) for n in
       ['null_stress_240cells.csv', 'v2_budget_sweep.csv', 'banking77_budget_sweep.csv']}
C = dict(HybridCertified='#007288', FreshUnconditional='#D55E00',
         FreshExact='#6A3D9A', NaiveReuse_Z05='#C88A00',
         NaiveReuse_Mean='#5A6570', AlwaysUpdate='#222222')
PN = dict(HybridCertified='HybridCertified', FreshUnconditional='FreshUncond',
          FreshExact='FreshExact', NaiveReuse_Z05='Naive-Z',
          NaiveReuse_Mean='Naive-Mean', AlwaysUpdate='AlwaysUpdate')
POL = list(PN)
FAMILY = [('v2_qwen', 'qwen3_8b', 'Qwen3-8B (N=40)', C['HybridCertified']),
          ('v2_mistral', 'mistral7b', 'Mistral-7B (N=24)', '#D55E00')]
plt.rcParams.update({'font.family':'serif', 'font.size':10,
    'pgf.texsystem':'pdflatex', 'text.usetex':True, 'pgf.rcfonts':False,
    'pgf.preamble':r'\usepackage{type1cm}\usepackage{amsmath,amssymb}\usepackage[outline]{contour}\contourlength{1.2pt}', 'axes.labelsize':10.5,
    'xtick.labelsize':10, 'ytick.labelsize':10, 'legend.fontsize':8.5,
    'pdf.fonttype':42, 'ps.fonttype':42, 'axes.spines.top':False,
    'axes.spines.right':False, 'axes.linewidth':.75,
    'lines.linewidth':1.45, 'lines.markersize':3.8,
    'savefig.facecolor':'white'})
M = dict(status='PENDING_VISUAL_REVIEW', created_utc=datetime.now(timezone.utc).isoformat(),
         task='Native pdflatex/PGF replotting of released evidence; no new experiment',
         new_model_calls=0, new_training=0, new_cost_CNY=0,
         palette=C, figures=[], checks={}, notes=[
    'Original facts, arrays, tables, figures and archives are read-only.',
    'Intervals on recipe acceptance are diagnostic Clopper-Pearson references, not Type-I proofs.',
    'SIGMORPHON-Mixed is the public label for archived Mixed-Regime v2; original inference families are unchanged.',
    'Banking77 B256 and B334 retain separate original Holm-four families. Budget sweeps are descriptive.',
    'Phase heatmaps use the exact binomial-sum iid surrogate at d=.22, not a theorem for selected empirical streams.',
    'Certificate savings are virtual audit endpoints, not measured GPU or currency savings.',
    'Winner64 frontier is retrospective N64; the safety figure has no empirical Hybrid operating point.',
    'MC null cell K1, rho=.95, d=.22 is 4.856%, so not every K1 realization exceeds 5%.',
    'MC heatmaps are descriptive finite-simulation summaries; a cell above 5% is not by itself a significance test.',
    'All MC heatmaps are standalone. The two frontier figures retain the requested two stacked axes.'
])
M['environment']=dict(python=platform.python_version(),conda='ml',numpy=np.__version__,matplotlib=matplotlib.__version__)
M['typography']=dict(backend='pgf',texsystem='pdflatex',usetex=True,family='Computer Modern',rcfonts=False,
                     preamble=plt.rcParams['pgf.preamble'],preview='pdftoppm -png -r 300')

def close(a,b):
    assert np.allclose(a,b,rtol=1e-11,atol=1e-12), (a,b)

def clean(ax, axis='y'):
    ax.grid(axis=axis, color='#B7BDC5', alpha=.25, linewidth=.6)
    ax.set_axisbelow(True)
    ax.tick_params(width=.7, length=3)

def panel(size, left=.19, bottom=.22, right=.97, top=.96):
    fig,ax=plt.subplots(figsize=size)
    fig.subplots_adjust(left=left,bottom=bottom,right=right,top=top)
    clean(ax)
    return fig,ax

def key_v2(p):
    return p+'167' if p in ['FreshUnconditional','FreshExact'] else p

def cp(k,n):
    return [0 if k==0 else beta.ppf(.025,k,n-k+1),
            1 if k==n else beta.ppf(.975,k+1,n-k)]

def verify_data():
    counts=dict(policy_means=0, recipe_intervals=0)
    for kind,filename in [('v2','v2_released_compact.npz'),('bank','banking77_released_compact.npz')]:
        with np.load(D/filename) as a:
            gain=(a['t_child'].astype(float)-a['t_parent']).mean(1)
            if kind=='v2':
                cases=[(F[key],a['model_tags']==tag,a['actions'],True) for key,tag,_,_ in FAMILY]
            else:
                cases=[(F['banking77']['budgets'][str(b)],np.ones(len(gain),bool),a['actions'][:,j],False)
                       for j,b in enumerate(a['budgets'])]
            for s,mask,actions,is_v2 in cases:
                for p in POL:
                    name=key_v2(p) if is_v2 else p
                    act=actions[:,list(a['policy_names']).index(name)]
                    r=s['policies'][name]; vals=gain[mask]*act[mask]
                    close(vals.mean(),r['gain_over_no_update'])
                    err=t.ppf(.975,len(vals)-1)*vals.std(ddof=1)/np.sqrt(len(vals))
                    target=r['gain_unstratified_t' if is_v2 else 'gain_cohort_t']['ci95']
                    close([vals.mean()-err,vals.mean()+err],target)
                    counts['policy_means']+=1
                    for subset in ['G1','G2a_G2b']:
                        take=mask & ((a['regimes']=='G1') if subset=='G1' else np.isin(a['regimes'],['G2a','G2b']))
                        k=int(act[take].sum());n=int(take.sum());rr=r['rates_by_subset'][subset]
                        assert (k,n)==(rr['accepted'],rr['denominator'])
                        close(k/n,rr['rate']);close(cp(k,n),rr['binomial_reference_cp95'])
                        counts['recipe_intervals']+=1
    for row,source in zip(CSV['null_stress_240cells.csv'],F['null_simulation']['cells']):
        assert int(row['cell'])==source['cell']
        for p in ['HybridCertified','FreshUnconditional','NaiveReuse_Z05']:
            close(float(row[p+'_rate']),source['policies'][p]['rate'])
    assert len(CSV['null_stress_240cells.csv'])==240
    assert sum(int(r['replicates']) for r in CSV['null_stress_240cells.csv'])==12000000
    for row in CSV['v2_budget_sweep.csv']+CSV['banking77_budget_sweep.csv']:
        src=next(x for x in F['phase']['empirical_sweep'] if x['study']==row['study'] and x['group']==row['group'] and x['budget']==int(row['budget']))
        close(float(row['utility_difference']),src['utility']['mean'])
        close(float(row['acceptance_difference']),src['acceptance_difference'])
    M['checks']['data_recomputation']=counts
    M['checks']['mc_csv_cells_match_facts']=240
    M['checks']['budget_sweep_csv_rows_match_facts']=40

def finite(v):
    a=np.asarray(v,dtype=float); assert np.isfinite(a).all()
    return dict(shape=list(a.shape),minimum=float(a.min()),maximum=float(a.max()))

def save(fig,name,source,caption,series):
    for obj in fig.findobj(Text):
        obj.set_text(re.sub(r'(?<!\\)%',r'\\%',obj.get_text()))
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer(); bounds=[]
    for obj in list(fig.axes)+list(fig.legends)+list(fig.texts):
        if not obj.get_visible():continue
        bb=obj.get_tightbbox(renderer)
        if bb.width and bb.height and (bb.x0<-.5 or bb.y0<-.5 or bb.x1>fig.bbox.width+.5 or bb.y1>fig.bbox.height+.5):
            bounds.append([type(obj).__name__,list(bb.bounds)])
    assert not bounds, (name,'Text outside page',bounds)
    assert not any(ax.get_title() for ax in fig.axes), name
    fig.savefig(O/(name+'.pdf'))
    subprocess.run(['pdftoppm','-png','-r','300','-singlefile',str(O/(name+'.pdf')),str(O/'png_preview'/name)],check=True,capture_output=True)
    M['figures'].append(dict(name=name,source=source,caption=caption,
        size_inches=fig.get_size_inches().tolist(),data_arrays={k:finite(v) for k,v in series.items()},
        text_within_page=True,top_title=False,baked_panel_letters=False,bottom_caption=False))
    plt.close(fig)
    print('Rendered '+name,flush=True)

def mechanism():
    for key,stem,title in [('synthetic','synthetic','Synthetic linear systems'),('ag_news','agnews','AG News')]:
        r=F['overlap'][key];fig,ax=panel((3.6,2.8),left=.23,bottom=.22,top=.90)
        arrays={};x=np.array(r['alpha'])
        for field,label,col,ls,marker in [('observed','Observed',C['HybridCertified'],'-','o'),
                 ('frozen_gaussian','Frozen Gaussian',C['FreshUnconditional'],'--','s')]:
            a=np.array(r[field]);mu=a.mean(0);hw=t.ppf(.975,r['n']-1)*a.std(0,ddof=1)/np.sqrt(r['n'])
            ax.plot(x,mu,label=label,color=col,ls=ls,marker=marker,ms=3.2)
            ax.fill_between(x,mu-hw,mu+hw,color=col,alpha=.13,lw=0)
            arrays[field]=mu;arrays[field+'_ci']=np.array([mu-hw,mu+hw])
        ab=np.array(r['ablation']).mean(0);close(ab,np.zeros_like(ab))
        ax.plot(x,ab,':',color=C['NaiveReuse_Mean'],lw=1.4,label='Zero covariance')
        ax.set(xlabel=r'Reuse fraction $\alpha$',ylabel=r'$D(\alpha)$ (nats)',xlim=(-.025,1.025))
        ax.set_xticks([0,.25,.5,.75,1],['0','.25','.50','.75','1'])
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,-3),useMathText=True)
        low=min(v.min() for k,v in arrays.items());ax.set_ylim(low*1.20,.00055)
        ax.legend(loc='upper right',frameon=False,fontsize=8.1,borderaxespad=.1,labelspacing=.2,handlelength=2.0)
        ax.text(.04,.07,rf'$\Psi={r["Psi"]["mean"]*1000:.2f}\times10^{{-3}}$ nats',
                transform=ax.transAxes,fontsize=9,color='#3A4048')
        close(np.array(r['observed']).mean(0)[-1],-r['Psi']['mean'])
        save(fig,'fig_mech_'+stem,'paper_facts_verified.json: overlap.'+key,
             title+': 32 banks. Observed and frozen Gaussian overlap curves with pointwise bank t(31) 95% bands; these are not simultaneous bands. Zero-covariance ablation is zero. The archived convention is D(1) = -Psi.',arrays)

def inflection():
    y=np.arange(6)
    for subset,stem,size in [('G2a_G2b','accept_g2',(3.2,3.0)),('G1','accept_g1',(3.2,3.0)),('gain','net_gain',(3.5,3.0))]:
        fig,ax=panel(size,left=.425 if subset!='gain' else .39,bottom=.19,top=.78,right=.97)
        arrays={};handles=[]
        for j,(key,tag,label,col) in enumerate(FAMILY):
            s=F[key];yy=y+(j-.5)*.32
            if subset=='gain':
                mu=np.array([s['policies'][key_v2(p)]['gain_over_no_update'] for p in POL])*100
                ci=np.array([s['policies'][key_v2(p)]['gain_unstratified_t']['ci95'] for p in POL])*100
            else:
                rates=[s['policies'][key_v2(p)]['rates_by_subset'][subset] for p in POL]
                mu=np.array([r['rate'] for r in rates])*100
                ci=np.array([r['binomial_reference_cp95'] for r in rates])*100
            ax.errorbar(mu,yy,xerr=[mu-ci[:,0],ci[:,1]-mu],fmt='o' if j==0 else 's',color=col,ms=3.6,capsize=2,lw=1.1)
            handles.append(Line2D([],[],marker='o' if j==0 else 's',color=col,label=label,lw=1.1,ms=3.6))
            arrays[tag+'_estimate']=mu;arrays[tag+'_ci']=ci
        ax.set_yticks(y,[PN[p] for p in POL]);ax.tick_params(axis='y',length=0,pad=4,labelsize=10.5)
        ax.set_ylim(5.55,-.55);ax.grid(False);clean(ax,'x')
        if subset=='gain':
            ax.set_xlabel('Gain vs. NoUpdate (pp)',fontsize=10);ax.axvline(0,color=C['AlwaysUpdate'],lw=.8,zorder=0)
        else:
            ax.set(xlabel='Acceptance (%)',xlim=(-5,105));ax.set_xticks([0,50,100])
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.56,.995),ncol=1,fontsize=10,frameon=False,labelspacing=.24)
        caption='SIGMORPHON-Mixed: Qwen3-8B N40 and Mistral-7B N24, prospective B334. '
        caption+=('Deployment gain relative to NoUpdate with ordinary cohort t 95% intervals.' if subset=='gain' else
                  ('Beneficial G1' if subset=='G1' else 'Degrading G2a/G2b')+' recipe acceptance with diagnostic Clopper-Pearson 95% intervals. Assigned recipes are not known nulls.')
        save(fig,'fig_inflect_'+stem,'paper_facts_verified.json: v2_qwen/v2_mistral; independently checked against v2_released_compact.npz',caption,arrays)

def banking():
    fig,ax=panel((3.5,2.9),left=.395,bottom=.19,top=.79)
    arrays={};handles=[]
    for j,(sub,label,col,mk) in enumerate([('G1','Beneficial (G1)',C['HybridCertified'],'o'),('G2a_G2b','Degrading (G2a/G2b)',C['FreshUnconditional'],'s')]):
        rates=[F['banking77']['budgets']['256']['policies'][p]['rates_by_subset'][sub] for p in POL]
        mu=np.array([r['rate'] for r in rates])*100;ci=np.array([r['binomial_reference_cp95'] for r in rates])*100
        ax.errorbar(mu,np.arange(6)+(j-.5)*.32,xerr=[mu-ci[:,0],ci[:,1]-mu],fmt=mk,color=col,capsize=2,lw=1.05,ms=3.5)
        handles.append(Line2D([],[],color=col,marker=mk,label=label,ms=3.5));arrays[sub]=mu;arrays[sub+'_ci']=ci
    ax.set_yticks(np.arange(6),[PN[p] for p in POL]);ax.tick_params(axis='y',length=0,labelsize=10.5)
    ax.set(xlim=(-5,105),ylim=(5.55,-.55),xlabel='Acceptance (%)');ax.set_xticks([0,50,100]);ax.grid(False);clean(ax,'x')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.56,.995),frameon=False,fontsize=9.5,labelspacing=.24)
    save(fig,'fig_b77_acceptance','paper_facts_verified.json: banking77.budgets.256.policies',
         'Banking77-Mixed N48, primary B256. Each assigned recipe group contains 24 cohorts. Intervals are diagnostic Clopper-Pearson 95% references, not evidence of a universal Type-I guarantee.',arrays)
    fig,ax=panel((3.6,2.9),left=.20,bottom=.22,top=.73)
    budgets=np.array(list(map(int,F['banking77']['budgets'])));arrays={}
    # Nested markers retain exact coincident coordinates without jitter.
    styles=[('HybridCertified','o','-',2.1,5.2,4),
            ('FreshUnconditional','s','--',1.8,4.1,5),
            ('FreshExact','^','-.',1.6,9.8,6),
            ('NaiveReuse_Z05','D',(0,(3,1.5)),1.5,9.0,3),
            ('NaiveReuse_Mean','x',':',1.4,4.0,7)]
    handles=[]
    for p,mk,ls,lw,ms,z in styles:
        v=np.array([F['banking77']['budgets'][str(b)]['policies'][p]['gain_over_no_update']*100 for b in budgets])
        ax.plot(budgets,v,color=C[p],ls=ls,lw=lw,zorder=z)
        face='none' if p=='FreshExact' else C[p]
        edge=C[p] if p in ['FreshExact','NaiveReuse_Mean'] else 'white'
        ax.plot(budgets,v,ls='none',color=C[p],marker=mk,ms=ms,mfc=face,mec=edge,mew=1.0,zorder=10+z)
        handles.append(Line2D([],[],label=PN[p],color=C[p],ls=ls,lw=lw,marker=mk,ms=min(ms,6),mfc=face,mec=edge,mew=.8))
        arrays[p]=v
    ax.set(xlabel=r'Incremental budget $B$',ylabel='Gain vs. NoUpdate (pp)',ylim=(5.02,5.98),xlim=(245,523))
    ax.set_xticks(budgets);ax.tick_params(axis='x',labelsize=9)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.55,.995),ncol=2,frameon=False,fontsize=9,columnspacing=.8,labelspacing=.25)
    save(fig,'fig_b77_budget_sweep','paper_facts_verified.json: banking77.budgets',
         'Banking77 N48, descriptive budget sweep. B256 and B334 are the original primary and secondary budgets with separate Holm-four families; other budgets are descriptive. Coincident curves are shown without jitter. AlwaysUpdate (-11.4309 pp) and NoUpdate (zero) are omitted from this zoomed audit-policy panel.',arrays)
    fig,ax=panel((3.5,2.9),left=.21,bottom=.20,top=.77)
    arrays={};x=np.arange(2);w=.23
    for j,p in enumerate(['HybridCertified','FreshUnconditional','FreshExact']):
        v=[F['banking77']['budgets'][str(b)]['policies'][p]['certificate']['mean_saved'] for b in [256,334]]
        ax.bar(x+(j-1)*w,v,w,color=C[p],label=PN[p]);arrays[p]=v
        for xx,z in zip(x+(j-1)*w,v):ax.text(xx,z+1.5,f'{z:.1f}',ha='center',va='bottom',fontsize=9.2)
    for i,b in enumerate([256,334]):
        h=arrays['HybridCertified'][i];u=arrays['FreshUnconditional'][i]
        ax.text(i,133,rf'$\mathbf{{{h/u:.2f}}}\times$',ha='center',fontsize=10)
    ax.set_xticks(x,[r'$B=256$',r'$B=334$']);ax.set(ylabel='Virtual endpoints saved',ylim=(0,145))
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.56,1),ncol=2,frameon=False,fontsize=9,columnspacing=.8,labelspacing=.3)
    save(fig,'fig_b77_cert_savings','paper_facts_verified.json: banking77.budgets.256/334.policies.*.certificate',
         'Mean virtual endpoint evaluations saved by decision-preserving certificates, relative to each full budget. Ratios are HybridCertified/FreshUncond savings (not ratios of used cost). Savings are virtual audit queries, not GPU or monetary savings.',arrays)

def phase():
    cmap=LinearSegmentedColormap.from_list('RdBu_truncated',plt.get_cmap('RdBu')(np.linspace(.12,.88,256)))
    badge=dict(facecolor='white',edgecolor='#CCCCCC',linewidth=.5,alpha=.88,boxstyle='round,pad=.28')
    for b,size in [(256,(3.8,3.3)),(334,(4.2,3.3))]:
        fig,ax=panel(size,left=.17 if b==256 else .15,bottom=.19,right=.97 if b==256 else .79,top=.97)
        ax.grid(False);gap=PH['map'+str(b)]*100
        im=ax.pcolormesh(PH['gain']*100,PH['drag']*100,gap,cmap=cmap,norm=TwoSlopeNorm(0,-26,26),
                         shading='auto',edgecolors='face',linewidth=.75,antialiased=False,rasterized=False)
        co=ax.contour(PH['gain']*100,PH['drag']*100,gap,levels=[0],colors='#242832',linewidths=1.5)
        ax.clabel(co,fmt={0:r'\contour{white}{equal power}'},manual=[(2.0,.55)],inline=True,fontsize=8.6)
        ax.set(xlabel=r'True gain $\Delta$ (pp)',ylabel=r'Selection drag $\delta_S$ (pp)',xlim=(0,15),ylim=(0,4))
        ax.set_xticks([0,5,10,15]);ax.set_yticks([0,1,2,3,4])
        ax.text(.04,.94,'Fresh advantage',transform=ax.transAxes,ha='left',va='top',fontsize=9,color='#A52A2A',fontweight='bold',bbox=badge)
        ax.text(.96,.055,'Reuse advantage',transform=ax.transAxes,ha='right',fontsize=9,color='#005F73',fontweight='bold',bbox=badge)
        arrays={'power_difference_pp':gap}
        points=[('Banking77 G1','Banking77 G1','*','#242832',(7.0,1.0),'center')]
        if b==334:
            points=[('Morphology48','Morph-I','o',C['HybridCertified'],(3.3,1.72),'center'),
                    ('Winner64','Morph-II','s',C['FreshUnconditional'],(4.8,.67),'center'),
                    ('v2 Qwen3-8B G1','Qwen G1','^',C['HybridCertified'],(6.7,2.45),'center'),
                    ('v2 Mistral-7B G1','Mistral G1','D','#D55E00',(14.6,1.84),'right'),
                    ('Banking77 G1','Banking77 G1','*','#242832',(14.5,.58),'right')]
        for key,label,mk,col,textpos,ha in points:
            r=next(g for g in F['audit']['groups'] if g['dataset']==key)
            xy=(100*r['gain']['mean'],100*r['positive_selection_drag']['mean']);arrays[label]=xy
            ax.scatter(*xy,s=46 if mk!='*' else 72,marker=mk,color=col,edgecolor='white',linewidth=1.0,zorder=5)
            ax.annotate(r'\contour{white}{'+label+'}',xy,xytext=textpos,ha=ha,va='center',fontsize=8.3,
                        arrowprops=dict(arrowstyle='-',color='#222222',lw=.8,shrinkA=2,shrinkB=4),zorder=6)
        if b==334:
            cax=fig.add_axes([.825,.19,.032,.78]);cb=fig.colorbar(im,cax=cax,ticks=[-26,-13,0,13,26])
            cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face')
            cb.ax.tick_params(labelsize=8.5,pad=2);cb.set_label('Power difference (pp)',fontsize=9.5,labelpad=4)
        save(fig,'fig_phase_b'+str(b),'phase_diagram_arrays.npz: map'+str(b)+'; paper_facts_verified.json: audit.groups',
             f'Exact binomial-sum iid surrogate at B={b}, d=0.22; common color range [-26,+26] pp for HybridCertified minus FreshUncond power. Operating points are retrospective empirical means; Banking77 G1 has d_S=0.197, distinct from the background. This is not a post-selection validity theorem.',arrays)

def crossover():
    for kind in ['accept','utility']:
        fig,ax=panel((3.7,2.9),left=.22,bottom=.23,top=.74);arrays={};theory=[];emp=[]
        for r,ls in zip(F['phase']['theory_curves'],['-','--',':']):
            field='power_difference' if kind=='accept' else 'utility_difference'
            label=rf'{r["delta"]*100:g}/{r["drag"]*100:g} pp'
            h,=ax.plot(PH['budgets']/256,np.array(r[field])*100,ls=ls,color='#7A828C',lw=1.0,alpha=.75,label=label,zorder=2)
            theory.append(h);arrays['surrogate_'+label]=np.array(r[field])*100
        specs=([('v2_budget_sweep.csv','qwen3_8b G1','Qwen G1',C['HybridCertified'],'o'),
                ('v2_budget_sweep.csv','mistral7b G1','Mistral G1','#D55E00','s'),
                ('banking77_budget_sweep.csv','G1','Banking77 G1','#2C2F6C','^')] if kind=='accept' else
               [('v2_budget_sweep.csv','All','SIGMORPHON-Mixed (All 64)',C['HybridCertified'],'o'),
                ('banking77_budget_sweep.csv','All','Banking77 (All 48)',C['FreshUnconditional'],'s')])
        for file,group,label,col,mk in specs:
            rows=sorted([r for r in CSV[file] if r['group']==group],key=lambda r:int(r['budget']))
            x=[int(r['budget'])/256 for r in rows];field='acceptance_difference' if kind=='accept' else 'utility_difference'
            vals=[float(r[field])*100 for r in rows]
            h,=ax.plot(x,vals,color=col,marker=mk,ms=5,label=label,lw=1.9,mec='white',mew=.6,zorder=4);emp.append(h);arrays[label]=vals
        ax.axhline(0,color=C['AlwaysUpdate'],lw=.75)
        ax.set(xlabel=r'Budget ratio $B/n_S$ ($n_S = 256$)',xlim=(.99,2.01),
               ylabel='Power / acceptance\ndifference (pp)' if kind=='accept' else 'Deployment utility\ndifference (pp)')
        ax.set_xticks([1,1.25,1.5,1.75,2],['1.0','1.25','1.5','1.75','2.0'])
        fig.legend(handles=theory,loc='upper center',bbox_to_anchor=(.56,1.01),ncol=3,frameon=False,
                   fontsize=8,handlelength=2.0,columnspacing=.85,title=r'Surrogate $\Delta/\delta_S$',title_fontsize=8)
        fig.legend(handles=emp,loc='upper center',bbox_to_anchor=(.53,.855),ncol=3 if kind=='accept' else 2,
                   frameon=False,fontsize=7.7 if kind=='accept' else 8.0,columnspacing=.8,labelspacing=.2,handlelength=1.7)
        save(fig,'fig_crossover_'+kind,'phase_diagram_arrays.npz: budgets; paper_facts_verified.json: phase.theory_curves; data/csv/*_budget_sweep.csv',
             'HybridCertified minus FreshUncond under a fixed incremental budget. Gray curves are iid surrogates labeled by true gain/selection drag in pp. Empirical curves are descriptive frozen-policy replays; SIGMORPHON B256 is retrospective. '+
             ('Empirical acceptance curves use G1 subsets.' if kind=='accept' else 'Empirical utility curves use all 64 SIGMORPHON-Mixed and all 48 Banking77 cohorts, exactly as labeled in the CSV.'),arrays)

def null_and_certificates():
    fig,ax=panel((4.5,3.1),left=.14,bottom=.20,top=.78);ds=NG['d']*100;arrays={}
    for n,ls in [(256,'-'),(295,'--')]:
        for key,label in [('HybridCertified','Exact McNemar'),('NaiveReuse_Z05','Naive-Z')]:
            y=NG[f'{n}_{key}_0.0']*100
            ax.plot(ds,y,ls=ls,color=C[key],label=rf'{label}, $n={n}$',lw=1.4);arrays[f'{key}_{n}']=y
    ax.axhline(5,color=C['AlwaysUpdate'],lw=.85);ax.axhspan(5,5.85,color='#D55E00',alpha=.07)
    ax.set(xscale='log',xlim=(.5,40),ylim=(0,5.85),xlabel=r'Discordant rate $d$ (%)',ylabel='Type-I error (%)')
    ax.set_xticks([.5,1,2,5,10,20,40],['0.5','1','2','5','10','20','40']);ax.tick_params(axis='x',labelsize=9)
    cert=next(r['certified_supremum'] for r in F['null_exact']['rows']
              if r['n']==256 and r['policy']=='NaiveReuse_Z05' and r['delta']==0)
    max_xy=(100*cert['witness_d'],100*cert['lower']);arrays['certified_maximum_witness']=max_xy
    ax.annotate(f'Max Z: {100*cert["lower"]:.2f}%',xy=max_xy,xytext=(8,5.55),fontsize=9,
                arrowprops=dict(arrowstyle='->',color='#6F571F',lw=.7),color='#3A3D43')
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,1.0),
               ncol=2,fontsize=8.7,frameon=False,handlelength=2.0,labelspacing=.35,columnspacing=.8)
    inset=ax.inset_axes([.55,.13,.41,.30]);inset.set_facecolor('white')
    for n,ls in [(256,'-'),(295,'--')]:
        y=NG[f'{n}_NaiveReuse_Mean_0.0']*100;inset.plot(ds,y,ls=ls,color=C['NaiveReuse_Mean'],lw=1.1);arrays[f'Mean_{n}']=y
    inset.set(xscale='log',xlim=(.5,40),ylim=(20,50));inset.set_xticks([1,10],['1','10']);inset.set_yticks([20,35,50]);inset.tick_params(labelsize=7.5,length=2)
    inset.text(.03,1.05,'Naive-Mean (%)',transform=inset.transAxes,fontsize=8.3)
    save(fig,'fig_null_size_boundary','null_exact_grid.npz',
         'Exact known-iid-null rejection probabilities over discordant rates 0.5%-40%. Solid/dashed denote n256/n295. The exact McNemar curves are conservative; the Naive-Z supremum is about 5.20250%. The inset shows the naive-positive-mean rule. These are exact sums under known iid laws, separate from the selected-stream Monte Carlo experiment.',arrays)
    fig,ax=panel((5.2,3.0),left=.13,bottom=.27,top=.80)
    shown=[F['savings'][i] for i in [0,1,2,4,5,6,7]];x=np.array([0,1,2,3,4,5.3,6.7]);w=.23;arrays={}
    for j,p in enumerate(['HybridCertified','FreshExact','FreshUnconditional']):
        vals=[r['policies'][p]['mean_saved'] for r in shown];arrays[p]=vals
        ax.bar(x+(j-1)*w,vals,w,color=C[p],label=PN[p])
    for i,r in enumerate(shown):
        yy=max(r['policies'][p]['mean_saved'] for p in ['HybridCertified','FreshExact','FreshUnconditional'])
        ax.text(x[i],yy+3,rf'$\mathbf{{{r["hybrid_to_freshU_saved_ratio"]:.2f}}}\times$',ha='center',fontsize=11)
    labels=['Synth.\nNull','Synth.\nNear-\nNull','Synth.\nBenef.',r'Inflect.'+'\n'+r'($T\leq0$)', 'Inflect.\n(G1)', 'Banking77\n(B=256)', 'Banking77\n(B=334)']
    ax.set_xticks(x,labels);ax.tick_params(axis='x',labelsize=9.5,length=0,pad=6)
    ax.set(ylabel='Virtual endpoints saved',ylim=(0,133),xlim=(-.55,7.35))
    fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.55,.99),ncol=3,frameon=False,fontsize=9.5,columnspacing=.8,handlelength=1.8)
    save(fig,'fig_certificate_savings','paper_facts_verified.json: savings[0,1,2,4,5,6,7]',
         'Mean virtual endpoint evaluations saved. Ratios compare HybridCertified with FreshUncond savings. All groups use B334 except Banking77 B256. Synthetic groups average 80 predeclared cells each; Inflect. T<=0 is a post-hoc test-gain subset (N29), and Inflect. G1 has N32. Certificate decisions match the full endpoints exactly; this is not a measurement of GPU/currency savings.',arrays)

def appendix_frontiers():
    styles=[('HybridFull','HybridFull',C['HybridCertified'],'--','.'),
            ('HybridCertified','HybridCertified',C['HybridCertified'],'-','o'),
            ('FreshExact','FreshExact',C['FreshExact'],'-.','^'),
            ('FreshSeq','FreshSeq',C['NaiveReuse_Mean'],'-','s'),
            ('FreshUnconditional167','FreshUncond',C['FreshUnconditional'],'None','s')]
    for field,stem in [('budget','allowed'),('mean_endpoint_evals','consumed')]:
        fig,axes=plt.subplots(2,1,figsize=(3.8,3.8),sharex=True)
        fig.subplots_adjust(left=.19,bottom=.14,top=.98,right=.97,hspace=.14);arrays={}
        for method,label,col,ls,mk in styles:
            rows=[r for r in F['frontier']['records'] if r['method']==method and r['available']]
            xx=[r[field] for r in rows];acc=[r['acceptance']*100 for r in rows];gain=[r['net_gain']['mean']*100 for r in rows]
            axes[0].plot(xx,acc,color=col,ls=ls,marker=mk,ms=3.2,label=label)
            axes[1].plot(xx,gain,color=col,ls=ls,marker=mk,ms=3.2,label=label)
            arrays[method+'_x']=xx;arrays[method+'_acceptance']=acc;arrays[method+'_gain']=gain
        axes[0].axhline(100,color=C['AlwaysUpdate'],ls=':',lw=1.1,label='AlwaysUpdate')
        axes[1].axhline(F['frontier']['AlwaysUpdate']['mean_gain']*100,color=C['AlwaysUpdate'],ls=':',lw=1.1,label='AlwaysUpdate')
        axes[0].set(ylabel='Acceptance (%)',ylim=(0,106))
        axes[1].set(ylabel='Gain vs. NoUpdate (pp)',ylim=(-.8,10.0),xlim=(80,530),
                    xlabel='Allowed incremental endpoints' if field=='budget' else 'Consumed virtual endpoints')
        axes[1].set_xticks([100,200,300,400,500]);axes[1].set_yticks([0,5,10])
        for ax in axes:clean(ax)
        axes[1].legend(loc='lower right',bbox_to_anchor=(1,.025),fontsize=7.8,ncol=2,frameon=False,handlelength=1.6,columnspacing=.65,labelspacing=.2,borderaxespad=.2)
        save(fig,'fig_app_frontier_'+stem,'paper_facts_verified.json: frontier',
             'Winner64 N64 retrospective budget frontier by '+('allowed incremental' if field=='budget' else 'consumed virtual')+' endpoints. HybridFull and HybridCertified have identical decisions at each allowed budget. FreshUncond is a single frozen F167 point; no missing budgets are interpolated. This is not the Merged112 frontier.',arrays)

def safety():
    fig,ax=panel((4.5,3.1),left=.14,bottom=.20,top=.96)
    points=F['safety']['all_settings_ReuseFitted'];x=[100*r['accept_negative'] for r in points];y=[100*r['gain'] for r in points]
    ax.axvspan(0,5,color=C['HybridCertified'],alpha=.06);ax.axvline(5,color=C['HybridCertified'],ls='--',lw=.9)
    ax.scatter(x,y,s=18,color='#BBC2CB',label='ReuseFitted settings',zorder=2)
    arrays={'settings_x':x,'settings_y':y}
    for method,label,mk,col in [('ReuseFitted','ReuseFitted','*',C['FreshUnconditional']),('FreshMixed_167','FreshMixed167','s',C['FreshExact']),
                                ('AlwaysUpdate','AlwaysUpdate','^',C['AlwaysUpdate']),('NoUpdate','NoUpdate','o',C['NaiveReuse_Mean'])]:
        r=next(v for v in F['safety']['representative_methods'] if v['method']==method)
        xy=[100*r['accept_negative'],100*r['gain']];arrays[method]=xy
        ax.scatter(*xy,s=65 if mk=='*' else 28,marker=mk,color=col,label=label,zorder=3)
    ax.set(xlabel='Acceptance in harmful state (%)',ylabel='Prior-weighted gain (pp)',xlim=(-2,104),ylim=(-.14,max(y)+.20))
    ax.text(7,max(y)-.60,'5% bound',color=C['HybridCertified'],fontsize=8.6,va='top')
    ax.legend(loc='upper right',bbox_to_anchor=(1,.82),frameon=False,fontsize=8.3,labelspacing=.35)
    save(fig,'fig_app_safety_utility','paper_facts_verified.json: safety',
         'Known synthetic harmful-state acceptance versus prior-weighted gain. The 5% line marks the theoretical Hybrid bound under its assumptions, not an empirical Hybrid point; none is available in this source. ReuseFitted settings and the representative controls retain their original values.',arrays)

def mc_grid(role,d,metric):
    rows=[r for r in CSV['null_stress_240cells.csv'] if r['role']==role and float(r['d'])==d]
    ks=sorted({int(r['K']) for r in rows});rhos=sorted({float(r['rho']) for r in rows});a=np.empty((len(ks),len(rhos)))
    for i,k in enumerate(ks):
        for j,rho in enumerate(rhos):
            r=next(r for r in rows if int(r['K'])==k and float(r['rho'])==rho)
            a[i,j]=100*(float(r['NaiveReuse_Z05_rate']) if metric=='null' else float(r['HybridCertified_rate'])-float(r['FreshUnconditional_rate']))
    return ks,rhos,a

def mc_draw(fig,ax,role,d,metric,small=False):
    ks,rhos,a=mc_grid(role,d,metric)
    if metric=='null':
        cmap=LinearSegmentedColormap.from_list('nullsafe',[C['HybridCertified'],'#FBFAF7',C['NaiveReuse_Z05']])
        norm=TwoSlopeNorm(5,0,5.2)
    else:
        cmap=LinearSegmentedColormap.from_list('power',[C['FreshUnconditional'],'#F9FAFB',C['HybridCertified']]);norm=TwoSlopeNorm(0,-20,20)
        assert a.min()>=-20 and a.max()<=20
    im=ax.pcolormesh(np.arange(5),np.arange(6),a,cmap=cmap,norm=norm,edgecolors='face',linewidth=.4)
    ax.set_xlim(0,4);ax.set_ylim(5,0)
    ax.set_xticks(np.arange(4)+.5,[f'{v:g}' for v in rhos]);ax.set_yticks(np.arange(5)+.5,ks)
    ax.set(xlabel=r'Correlation $\rho$',ylabel=r'Parents $K$');ax.tick_params(length=0,labelsize=8.3 if small else 10)
    if small:ax.xaxis.label.set_size(9);ax.yaxis.label.set_size(9)
    for i in range(5):
        for j in range(4):
            rgba=cmap(norm(a[i,j]));lum=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            ax.text(j+.5,i+.5,f'{a[i,j]:.2f}',ha='center',va='center',color='white' if lum<.48 else '#242832',fontsize=8 if small else 9.3)
    return im,a

def monte_carlo():
    specs=[('null',.05,'null','fig_app_mc_null_z_05'),('null',.22,'null','fig_app_mc_null_z_22'),
           ('beneficial',.22,'beneficial','fig_app_mc_power_22')]
    for role,d,metric,name in specs:
        fig,ax=panel((3.8,2.8),left=.16,bottom=.21,right=.78,top=.96)
        im,a=mc_draw(fig,ax,role,d,metric)
        cax=fig.add_axes([.81,.21,.035,.75]);cb=fig.colorbar(im,cax=cax,ticks=[0,2,4,5,5.2] if metric=='null' else [-20,-10,0,10,20])
        cb.solids.set_rasterized(False);cb.solids.set_edgecolor('face');cb.ax.tick_params(labelsize=9)
        cb.set_label('Rejection rate (%)' if metric=='null' else 'Acceptance gain (pp)',fontsize=9.5)
        caption=(f'Naive-Z null rejection rate at d={d:g}. ' if metric=='null' else 'HybridCertified minus FreshUncond beneficial acceptance at d=0.22. ')
        caption+='Each displayed cell has 50,000 replicates from the fixed 240-cell, 12-million-replicate grid. Values are descriptive Monte Carlo estimates. No replicates were regenerated.'
        save(fig,name,'data/csv/null_stress_240cells.csv: '+f'role={role}, d={d}',caption,{'cell_percentages':a})


if __name__ == '__main__':
    O.mkdir(parents=True, exist_ok=True)
    (O/'png_preview').mkdir(exist_ok=True)
    verify_data()
    mechanism(); inflection(); banking(); phase(); crossover()
    null_and_certificates(); appendix_frontiers(); safety(); monte_carlo()
    M['status'] = 'RENDERED_FROM_RELEASED_EVIDENCE'
    (O/'captions.json').write_text(json.dumps({r['name']:r['caption'] for r in M['figures']}, indent=2)+'\n')
    (O/'manifest.json').write_text(json.dumps(M, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'figures':len(M['figures']), 'checks':M['checks']}))
