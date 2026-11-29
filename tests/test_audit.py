"""Small exhaustive completion checks and independent exact-tail comparisons."""
from fractions import Fraction
from itertools import product
from math import comb
import unittest
import numpy as np
from hybridcert import critical, endpoint_audit, exact_certificate


def accepts(b,c,cutoff=Fraction(1,20)):
    return Fraction(sum(comb(b+c,k) for k in range(b,b+c+1)),2**(b+c)) <= cutoff


class AuditTests(unittest.TestCase):
    def test_integer_boundaries(self):
        for cutoff in [Fraction(1,20),Fraction(57,1000)]:
            boundary=critical(30,cutoff)
            for m in range(31):
                for b in range(m+1):self.assertEqual(bool(b>=boundary[m]),accepts(b,m-b,cutoff))

    def test_completion_extrema(self):
        for b,c,u0,u1,f in product(range(3),range(3),range(3),range(3),range(2)):
            reachable=[]
            for repairs in range(u0+1):
                for regressions in range(u1+1):
                    for fresh in product([-1,0,1],repeat=f):
                        reachable.append(accepts(b+repairs+fresh.count(1),c+regressions+fresh.count(-1)))
            self.assertEqual(all(reachable),accepts(b,c+u1+f))
            self.assertEqual(any(reachable),accepts(b+u0+f,c))

    def test_stream_action_and_cost(self):
        # Every binary stream with two cached and two atomic fresh pairs.
        for bits in product([0,1],repeat=8):
            ps,cs,fp,fc=[np.array(bits[i:i+2],dtype=np.int8) for i in [0,2,4,6]]
            result=endpoint_audit(ps,cs,fp,fc,2)
            d=np.r_[cs-ps,fc-fp]
            self.assertEqual(result['accept'],accepts(int((d>0).sum()),int((d<0).sum())))
            self.assertEqual(result['used']+result['saved'],6)
            self.assertNotEqual(result['used'],5)  # Fresh pairs cannot be split.

    def test_fresh_calibration(self):
        bound=exact_certificate(167,Fraction(57,1000))
        self.assertLessEqual(Fraction(bound['upper_rational']),Fraction(1,20))

    def test_invalid_binary_input(self):
        with self.assertRaises(AssertionError):endpoint_audit([256],[0],[],[],0)


if __name__=='__main__':unittest.main()
