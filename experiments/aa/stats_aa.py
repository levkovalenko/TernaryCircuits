"""A pair is an observation within a prompt. Inference uses prompt means."""
from collections import defaultdict
from math import exp, log, log1p, sqrt
from statistics import mean, variance
from scipy.stats import nct, t


def pairs(phases):
    groups=defaultdict(list)
    for r in phases:
        key=(r['suite'],r['case'],int(r['length']),int(r['rep']),r['phase'])
        groups[key].append(r)
    for (suite,name,length,rep,phase),rows in groups.items():
        order=''.join(dict.fromkeys(r['version'] for r in rows))
        assert order in ('AB','BA')
        assert len(rows)==(3 if suite=='positive' else 2)
        for clock in ('busy','wall'):
            def seconds(arm):
                return sum(float(r[clock]) for r in rows if r['version']==arm)
            a,b=seconds('A'),seconds('B')
            yield dict(suite=suite,case=name,length=length,rep=rep,phase=phase,order=order,
                       clock=clock,A_s=a,B_s=b,log_ratio=log(a/b))


def by_prompt(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row['case']].append(row['log_ratio'])
    assert len({len(v) for v in groups.values()})==1
    return list(groups.values())


def estimate(samples):
    means=[mean(v) for v in samples]
    center=mean(means)
    if len(means)==1:
        return exp(center),None,None
    half=t.ppf(.975,len(means)-1)*sqrt(variance(means)/len(means))
    return exp(center),exp(center-half),exp(center+half)


def components(samples):
    assert len(samples)>1 and all(len(v)==2 for v in samples)
    within=mean(variance(v) for v in samples)
    between=max(0.,variance([mean(v) for v in samples])-within/2)
    return between,within


def power(n,sigma,gain):
    # Paired two-sided t test on independent prompt means, positive alternative.
    if sigma==0: return 1.
    cutoff=t.ppf(.975,n-1)
    nc=sqrt(n)*log1p(gain)/sigma
    return float(nct.sf(cutoff,n-1,nc)+nct.cdf(-cutoff,n-1,nc))


def required(sigma,gain):
    if sigma<=0: return None
    low,high=1,2
    while power(high,sigma,gain)<.8:
        low,high=high,2*high
    while high-low>1:
        n=(low+high)//2
        if power(n,sigma,gain)>=.8: high=n
        else: low=n
    return high


def minimum_gain(n,sigma):
    if n<2 or sigma<=0: return None
    low,high=0.,.01
    while power(n,sigma,high)<.8: high*=2
    for _ in range(40):
        mid=(low+high)/2
        if power(n,sigma,mid)<.8: low=mid
        else: high=mid
    return high
