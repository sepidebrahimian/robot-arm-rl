import unittest
import numpy as np
from identifier_source import History, coeff, params, NOM, SCALE, simulate, sample_grid
from robot_arm_rl.dynamics import model_terms

class CausalTest(unittest.TestCase):
    def test_inverse_dynamics_integral_identity(self):
        rng=np.random.default_rng(42)
        for _ in range(500):
            q,v,a=rng.normal(size=(3,2));theta=NOM+SCALE*rng.uniform(-1,1,4)
            M,C,G,F=model_terms(q,v,params(theta))
            m,h=coeff(q,v); eps=1e-5
            m_plus,_=coeff(q+eps*v,v+eps*a)
            m_minus,_=coeff(q-eps*v,v-eps*a)
            np.testing.assert_allclose(m@theta,M@v,rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(((m_plus-m_minus)/(2*eps)+h)@theta,M@a+C+G+F,rtol=1e-8,atol=1e-8)

    def test_no_history_no_adaptation_and_causal_rest(self):
        z=np.array([.1,.2,0.,0.]); a=History(z)
        theta=np.array([.82,1.15,.038,.06]);M,C,G,F=model_terms(z[:2],z[2:],params(theta))
        for _ in range(4):np.testing.assert_equal(a.push(G,z),NOM)
        e=a.push(G,z)
        for _ in range(195):e=a.push(G,z)
        self.assertLess(float(np.max(np.abs(e[:2]-theta[:2]))),.01)
        np.testing.assert_equal(e[2:],NOM[2:]) # no friction excitation at rest

    def test_fair_pair_and_improvement_on_sample_not_gate(self):
        truth=np.array([.88,1.17,.03,.067]); offset=np.array([.7,1.])
        b=simulate(truth,offset,'primary','clean',1,False)
        a=simulate(truth,offset,'primary','clean',1,True)
        np.testing.assert_equal(a['est5'],b['est5']) # no controller change before history available
        self.assertLess(a['rmse'],b['rmse'])
        self.assertLess(a['max_angle'],np.pi)
        self.assertLess(a['max_speed'],8.)

    def test_fresh_grid_reproducibility(self):
        a,b=list(sample_grid()),list(sample_grid())
        self.assertEqual(len(a),36)
        for r,s in zip(a,b):
            self.assertEqual(r[:3],s[:3])
            np.testing.assert_equal(r[3],s[3])
            np.testing.assert_equal(r[4],s[4])

if __name__=='__main__':unittest.main()
