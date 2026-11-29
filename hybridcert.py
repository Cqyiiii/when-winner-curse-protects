"""Exact binary update audits, completion certificates, and iid power calculations.

Adapted from the released experiment implementation. No model calls or file I/O.
Selection validity requires the assumptions stated in the paper; iid power is a surrogate.
"""
from fractions import Fraction as Q
from functools import lru_cache
from math import comb
import numpy as np
from scipy.stats import binom, norm

@lru_cache(None)
def critical(n, cutoff=Q(1,20)):
    result = []
    for k in range(n+1):
        tail, first = 0, k+1
        for b in range(k, -1, -1):
            tail += comb(k,b)
            if cutoff.denominator*tail <= cutoff.numerator*(1<<k):
                first = b
            else:
                break
        result.append(first)
    return np.array(result)


def z_critical(n):
    result = []
    for k in range(n+1):
        b = np.arange(k+1)
        total = 2*b-k
        variance_n = k-total.astype(float)**2/n
        z = np.divide(total*np.sqrt((n-1)/n), np.sqrt(np.maximum(variance_n,0)),
                      out=np.full(k+1,-np.inf), where=variance_n>0)
        z[(variance_n==0)&(total>0)] = np.inf
        yes = np.flatnonzero(z >= norm.isf(.05))
        result.append(int(yes[0]) if len(yes) else k+1)
    return np.array(result)


def power(n, delta, discordance, thresholds):
    """Exact binomial mixture evaluated in floating point; no Gaussian approximation."""
    delta, discordance = np.broadcast_arrays(delta, discordance)
    assert np.all(np.abs(delta) <= discordance+1e-14) and np.all(discordance>0)
    k = np.arange(n+1)
    theta = (discordance+delta)/(2*discordance)
    return np.sum(binom.pmf(k,n,discordance[...,None]) *
                  binom.sf(thresholds-1,k,theta[...,None]),axis=-1)


def null_integer_coefficients(n, thresholds):
    # All Bernstein coefficients share denominator 2**n.
    return [sum(comb(k,b) for b in range(int(thresholds[k]),k+1)) << (n-k)
            for k in range(n+1)]


def split_integer(coefs):
    """de Casteljau at 1/2, exact integers; new denominator = old * 2**degree."""
    n = len(coefs)-1
    left, right, row = [], [], list(coefs)
    for i in range(n+1):
        left.append(row[0] << (n-i))
        right.append(row[-1] << (n-i))
        row = [a+b for a,b in zip(row,row[1:])]
    return left,right[::-1]


def split_float(coefs):
    row=np.array(coefs); left=[];right=[]
    while len(row):
        left.append(row[0]);right.append(row[-1]);row=(row[:-1]+row[1:])/2
    return np.array(left),np.array(right[::-1])


def bernstein_float_bound(n, cutoff, depth=3):
    k=np.arange(n+1)
    blocks=[binom.sf(critical(n,cutoff)-1,k,.5)]
    for _ in range(depth):
        blocks=[part for block in blocks for part in split_float(block)]
    return max(float(max(x)) for x in blocks)


def exact_certificate(n, cutoff, depth=3):
    blocks=[null_integer_coefficients(n,critical(n,cutoff))]
    exponent=n
    for _ in range(depth):
        blocks=[part for block in blocks for part in split_integer(block)]
        exponent+=n
    upper=Q(max(max(x) for x in blocks),1<<exponent)
    assert upper <= Q(1,20), (n,cutoff,float(upper))
    return dict(n=n,cutoff=str(cutoff),cutoff_decimal=float(cutoff),
                dyadic_depth=depth,upper_rational=str(upper),upper=float(upper),
                method='Exact integer Bernstein coefficients, uniform dyadic subdivision')


def calibrate(n):
    if n==167:
        return exact_certificate(n,Q(57,1000))
    # Largest certified grid cutoff, not a claim of the globally optimal cutoff.
    lo,hi=500,1000
    while lo<hi:
        mid=(lo+hi+1)//2
        if bernstein_float_bound(n,Q(mid,10000)) < .05-1e-13:
            lo=mid
        else:
            hi=mid-1
    return exact_certificate(n,Q(lo,10000))


def endpoint_audit(ps,cs,pf,cf,nf,cutoff=Q(1,20)):
    """Replay S in original order, followed by atomic fresh pairs.

    Returns the endpoint-equivalent action, incremental calls used/saved, and
    zero decision distortion. Parent outcomes on S are already cached.
    """
    ps=np.asarray(ps);cs=np.asarray(cs)
    pf=np.asarray(pf)[:nf];cf=np.asarray(cf)[:nf]
    assert len(pf)==len(cf)==nf and len(ps)==len(cs)
    assert all(x.ndim==1 and np.isin(x,[0,1]).all() for x in (ps,cs,pf,cf))
    ps,cs,pf,cf=(x.astype(np.int8) for x in (ps,cs,pf,cf))
    n=len(ps)+nf;crit=critical(n,cutoff)
    r=g=0;ones=int(ps.sum());zeros=len(ps)-ones
    full=np.r_[cs-ps,cf-pf];full_decision=bool(np.sum(full>0)>=crit[np.sum(full!=0)])
    for step in range(n+1):
        fleft=nf-max(0,step-len(ps))
        worst=bool(r>=crit[r+g+ones+fleft])
        best=bool(r+zeros+fleft>=crit[r+g+zeros+fleft])
        if worst or not best:
            decision=worst
            assert decision==full_decision
            return dict(accept=decision,used=min(step,len(ps))+2*max(0,step-len(ps)),
                        saved=len(ps)+2*nf-min(step,len(ps))-2*max(0,step-len(ps)),distortion=0)
        if step<len(ps):
            old,new=int(ps[step]),int(cs[step]);ones-=old;zeros-=1-old
        else:
            old,new=int(pf[step-len(ps)]),int(cf[step-len(ps)])
        r+=new>old;g+=new<old
    raise AssertionError('Full endpoint must be resolved')

