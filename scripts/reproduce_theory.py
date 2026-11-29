"""Recompute both power maps and the displayed null curves, without simulation."""
from pathlib import Path
from fractions import Fraction
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hybridcert import critical, power, z_critical, exact_certificate


def main():
    facts=json.loads((ROOT/'data/paper_facts_verified.json').read_text())
    phase=np.load(ROOT/'data/phase_diagram_arrays.npz',allow_pickle=False)
    null=np.load(ROOT/'data/null_exact_grid.npz',allow_pickle=False)
    checks={}
    for budget in [256,334]:
        nh,nf=256+(budget-256)//2,budget//2
        cal=facts['theory_calibration'][str(nf)]
        certified=exact_certificate(nf,Fraction(cal['cutoff']),cal['dyadic_depth'])
        assert certified['upper_rational']==cal['upper_rational']
        effective=phase['gain'][None,:]-256/nh*phase['drag'][:,None]
        gap=power(nh,effective,.22,critical(nh))-power(nf,phase['gain'],.22,critical(nf,Fraction(cal['cutoff'])))[None,:]
        np.testing.assert_allclose(gap,phase['map'+str(budget)],rtol=1e-11,atol=1e-13)
        checks['power_map_'+str(budget)]=dict(cells=gap.size,max_absolute_error=float(np.max(np.abs(gap-phase['map'+str(budget)]))))
    for n in [256,295]:
        for name,bounds in [('HybridCertified',critical(n)),('NaiveReuse_Z05',z_critical(n)),('NaiveReuse_Mean',np.arange(n+1)//2+1)]:
            for delta in [0.,-.005]:
                values=power(n,delta,null['d'],bounds)
                key=f'{n}_{name}_{delta}'
                np.testing.assert_allclose(values,null[key],rtol=1e-11,atol=1e-13)
                checks[key]=dict(points=len(values),max_absolute_error=float(np.max(np.abs(values-null[key]))))
    out=ROOT/'results';out.mkdir(exist_ok=True)
    (out/'theory_reproduction.json').write_text(json.dumps(dict(status='PASS',scope='Exact binomial sums evaluated in floating point; iid surrogate, not the exact selected joint distribution',checks=checks),indent=2)+'\n')
    print(json.dumps(dict(status='PASS',power_map_cells=2*81*151,null_curve_points=12*1581,calibration_certificates=2)))


if __name__=='__main__':main()
