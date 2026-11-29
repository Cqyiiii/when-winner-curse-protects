"""Known-law, correlated-candidate simulation from the released CPU study.

Optional full rerun: 240 cells x 50,000 replicates. The default reproduction
workflow uses the archived aggregates and does not rerun these simulations.
"""
from pathlib import Path
from fractions import Fraction as Q
import sys, argparse, itertools, heapq, json
import numpy as np
from scipy.stats import beta
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hybridcert import critical, z_critical, power, null_integer_coefficients, split_integer

def cp(count,n):
    return [float(beta.ppf(.025,count,n-count+1)) if count else 0.,
            float(beta.ppf(.975,count+1,n-count)) if count<n else 1.]

def certified_grid_max(n,thresholds,tolerance=1e-10):
    """Exact rational Bernstein branch-and-bound over d in [1/200,2/5]."""
    coefs=null_integer_coefficients(n,thresholds)
    heap=[];counter=0;best=Q(0);best_d=Q(0)
    heapq.heappush(heap,(-float(Q(max(coefs),1<<n)),counter,coefs,n,Q(0),Q(1)))
    splits=0
    while heap:
        _,_,values,exponent,left,right=heapq.heappop(heap)
        upper=Q(max(values),1<<exponent)
        if upper-best<=Q(str(tolerance)):
            # Heap floats only choose traversal; exact max over all live bounds closes proof.
            all_upper=max([upper]+[Q(max(x[2]),1<<x[3]) for x in heap])
            if all_upper-best<=Q(str(tolerance)):
                return dict(lower=float(best),upper=float(all_upper),witness_d=float(best_d),
                            lower_rational=str(best),upper_rational=str(all_upper),splits=splits,
                            domain=[.005,.40],method='Exact integer dyadic Bernstein branch-and-bound; enclosure width <=1e-10')
            continue
        lvals,rvals=split_integer(values);mid=(left+right)/2;newexp=exponent+n;splits+=1
        if Q(1,200)<=mid<=Q(2,5):
            value=Q(lvals[-1],1<<newexp)
            if value>best:best,best_d=value,mid
        for a,b,v in ((left,mid,lvals),(mid,right,rvals)):
            if b<Q(1,200) or a>Q(2,5):continue
            counter+=1
            heapq.heappush(heap,(-float(Q(max(v),1<<newexp)),counter,v,newexp,a,b))
        assert splits<10000
    raise AssertionError('Max enclosure unexpectedly empty')


def draw_prefix(rng,counts,take):
    """Vectorized multivariate hypergeometric, including empty intervals."""
    counts=np.asarray(counts,dtype=np.int64)
    out=np.zeros_like(counts);remaining=counts.sum(axis=1);take=np.array(take,dtype=np.int64)
    assert np.all((0<=take)&(take<=remaining))
    for j in range(3):
        good=counts[:,j];bad=remaining-good
        live=(take>0)&(remaining>0)
        out[live,j]=rng.hypergeometric(good[live],bad[live],take[live])
        take-=out[:,j];remaining-=good
    out[:,3]=take
    return out


def certify_at(s_prefix,f_prefix,s_total,nf,thresholds):
    total=s_prefix+f_prefix
    r=total[:,1];g=total[:,2]
    sleft=s_total-s_prefix
    zeros=sleft[:,:2].sum(axis=1);ones=sleft[:,2:].sum(axis=1)
    fresh_left=nf-f_prefix.sum(axis=1)
    worst=r>=thresholds[r+g+ones+fresh_left]
    best=(r+zeros+fresh_left)>=thresholds[r+g+zeros+fresh_left]
    return worst|(~best),worst


def random_order_certificate(rng,s_counts,f_counts,thresholds):
    """First exact certificate under a uniform order, via conditional prefix splitting.

    A certificate is absorbing. At each midpoint, sample the unseen prefix using
    hypergeometric counts conditional on its two enclosing prefixes. This is
    distributionally identical to revealing a uniform random row permutation.
    """
    size=len(f_counts);ns=int(s_counts[0].sum());nf=int(f_counts[0].sum())
    assert np.all(s_counts.sum(axis=1)==ns) and np.all(f_counts.sum(axis=1)==nf)
    lo=np.zeros(size,dtype=int);hi=np.full(size,ns+nf,dtype=int)
    sl=np.zeros_like(s_counts);fl=np.zeros_like(f_counts)
    sh=s_counts.copy();fh=f_counts.copy()
    full=s_counts+f_counts
    final=full[:,1]>=thresholds[full[:,1]+full[:,2]]
    cert0,action0=certify_at(sl,fl,s_counts,nf,thresholds)
    assert np.all(action0[cert0]==final[cert0]);hi[cert0]=0
    while np.any(hi-lo>1):
        active=np.flatnonzero(hi-lo>1)
        mid=(hi[active]+lo[active])//2
        s_mid=sl[active]+draw_prefix(rng,sh[active]-sl[active],np.minimum(mid,ns)-np.minimum(lo[active],ns))
        f_mid=fl[active]+draw_prefix(rng,fh[active]-fl[active],np.maximum(mid-ns,0)-np.maximum(lo[active]-ns,0))
        done,action=certify_at(s_mid,f_mid,s_counts[active],nf,thresholds)
        assert np.all(action[done]==final[active][done]), 'Completion certificate distorted endpoint decision'
        done_ids=active[done];live_ids=active[~done]
        hi[done_ids]=mid[done];sh[done_ids]=s_mid[done];fh[done_ids]=f_mid[done]
        lo[live_ids]=mid[~done];sl[live_ids]=s_mid[~done];fl[live_ids]=f_mid[~done]
    done,action=certify_at(sh,fh,s_counts,nf,thresholds)
    # For stop-at-zero cases the enclosing high prefix was not updated above.
    assert np.all(done[~cert0]) and np.all(action[~cert0]==final[~cert0])
    used=np.minimum(hi,ns)+2*np.maximum(hi-ns,0)
    return final,ns+2*nf-used


def selection_counts(rng,n,k,rho,law,size):
    shared=rng.binomial(n,rho,size)
    common=rng.multinomial(shared,law)[:,None,:]
    independent=rng.multinomial((n-shared)[:,None],law,size=(size,k))
    candidates=common+independent
    winner=np.argmax(candidates[:,:,2:].sum(axis=2),axis=1)
    return candidates[np.arange(size),winner],winner


def simulate_cell(index,seed,role,d,k,rho,nrep):
    delta={'null':0.,'near_null':-.005,'beneficial':min(d/2,.05)}[role]
    law=np.array([.5-(d+delta)/2,(d+delta)/2,(d-delta)/2,.5-(d-delta)/2])
    assert np.all(law>=0) and abs(law.sum()-1)<1e-14
    rng=np.random.default_rng(seed)
    s,winner=selection_counts(rng,256,k,rho,law,nrep)
    f39=rng.multinomial(39,law,nrep);f167=f39+rng.multinomial(128,law,nrep)
    hybrid=s+f39
    crit=critical(295);zcrit=z_critical(295)
    measures={}
    for name,sc,fc,thresholds in [('HybridCertified',s,f39,crit),
          ('FreshExact',np.zeros_like(s),f167,critical(167)),
          ('FreshUnconditional',np.zeros_like(s),f167,critical(167,Q(57,1000)))]:
        decision,saved=random_order_certificate(rng,sc,fc,thresholds)
        count=int(decision.sum())
        measures[name]=dict(accepts=count,rate=count/nrep,ci95=cp(count,nrep),
            mcse=float(np.sqrt(count/nrep*(1-count/nrep)/nrep)),mean_saved=float(saved.mean()),
            saved_mcse=float(saved.std(ddof=1)/np.sqrt(nrep)),mean_used=float(334-saved.mean()),
            completion_distortions=0)
    for name,decision in [('NaiveReuse_Z05',hybrid[:,1]>=zcrit[hybrid[:,1]+hybrid[:,2]]),
                           ('NaiveReuse_Mean',hybrid[:,1]>hybrid[:,2])]:
        count=int(decision.sum());measures[name]=dict(accepts=count,rate=count/nrep,ci95=cp(count,nrep),
            mcse=float(np.sqrt(count/nrep*(1-count/nrep)/nrep)),mean_saved=0.,mean_used=334.,
            certificate_scope='No certificate used here; absence of a supplied certificate is not an impossibility theorem')
    drag=delta-(s[:,1]-s[:,2])/256
    parent_optimism=s[:,2:].sum(axis=1)/256-.5
    return dict(cell=index,role=role,delta=delta,d=d,K=k,rho=rho,replicates=nrep,
                seed_spawn_key=list(seed.spawn_key),selected_identity_counts=np.bincount(winner,minlength=k).tolist(),
                mean_selection_drag=float(drag.mean()),drag_mcse=float(drag.std(ddof=1)/np.sqrt(nrep)),
                mean_parent_optimism=float(parent_optimism.mean()),policies=measures)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Optional CPU rerun of the frozen simulation; no model calls.')
    parser.add_argument('cell',help='A cell index from 0 to 239, or all (12 million replicates).')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    cfg=json.loads((root/'configs/offline_design.json').read_text())
    cells=list(itertools.product(['null','near_null','beneficial'],cfg['discordance'],cfg['K'],cfg['rho']))
    selected=range(len(cells)) if args.cell=='all' else [int(args.cell)]
    assert all(0<=i<len(cells) for i in selected)
    seeds=np.random.SeedSequence(cfg['null_seed']).spawn(len(cells))
    out=root/'results/null_replay';out.mkdir(parents=True,exist_ok=True)
    for i in selected:
        path=out/f'{i:03d}.json'
        if path.exists():
            row=json.loads(path.read_text())
            assert row['cell']==i and row['replicates']==cfg['replicates_per_cell']
            print(f'Using completed cell {i}',flush=True)
            continue
        row=simulate_cell(i,seeds[i],*cells[i],cfg['replicates_per_cell'])
        path.write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
        print(f'Completed cell {i}: {row["replicates"]} replicates',flush=True)

