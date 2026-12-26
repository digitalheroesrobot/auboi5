"""Test interior path proposal gradients without ROS or hardware."""
import unittest
import numpy as np
from Integrated_Painting import _edge_corridor_residual, _corrected_corridor_residual
from Fixed_X_Dynamics import hole_sample_validator
from Painting_Timing import PlanRejected


class HoleCorridor(unittest.TestCase):
    def test_projected_penalty_and_gradient(self):
        start=np.zeros((4,3))
        delta=np.tile([.004,0.,0.],(4,1))
        squared=np.sum(delta**2,axis=1)
        radii=np.array([.0001,.001,.0001,.0001])
        changes=np.array([0.,.001,0.,0.])
        x=np.array([[.002,.0006,.0002],[.002,.002,.0003],
                    [-.001,.0008,0.],[.005,.0008,0.]])
        j=np.tile(np.eye(3),(4,1,1))
        def apply(p):
            return _edge_corridor_residual(p,j,start,delta,squared,radii,changes,2.)
        r,analytic=apply(x)
        for k in range(3):
            offset=np.eye(3)[k]*1e-8
            actual=(apply(x+offset)[0]-apply(x-offset)[0])/2e-8
            np.testing.assert_allclose(analytic[:,:,k],actual,rtol=2e-5,atol=1e-4)
        self.assertTrue(np.all(np.linalg.norm(r,axis=1)>0.))
    def test_corrected_corridor_endpoint_derivatives(self):
        x=np.array([[.002,.0009,.0002],[-.001,.0008,0.],[.005,.0008,0.]])
        a=np.zeros_like(x)
        b=np.tile([.004,0.,0.],(len(x),1))
        args=[x,a,b]
        _,*jacobians=_corrected_corridor_residual(*args,2.)
        for arg in range(3):
            for k in range(3):
                offset=np.eye(3)[k]*1e-8
                plus=list(args);minus=list(args)
                plus[arg]=args[arg]+offset;minus[arg]=args[arg]-offset
                actual=(_corrected_corridor_residual(*plus,2.)[0]-
                        _corrected_corridor_residual(*minus,2.)[0])/2e-8
                np.testing.assert_allclose(jacobians[arg][:,:,k],actual,rtol=2e-5,atol=1e-4)

    def test_original_corridor_uses_corrected_phase_gradient(self):
        x=np.array([[.002,.0014,.0002],[-.001,.0008,0.],[.005,.0008,0.]])
        a=np.zeros_like(x)
        b=np.tile([.004,.0003,0.],(len(x),1))
        source=(np.tile([0.,-.0001,0.],(len(x),1)),np.tile([.004,0.,0.],(len(x),1)),
                np.full(len(x),.0006),np.full(len(x),.0004))
        args=[x,a,b]
        _,*jacobians=_corrected_corridor_residual(*args,2.,source=source)
        for arg in range(3):
            for k in range(3):
                offset=np.eye(3)[k]*1e-8
                plus=list(args);minus=list(args)
                plus[arg]=args[arg]+offset;minus[arg]=args[arg]-offset
                actual=(_corrected_corridor_residual(*plus,2.,source=source)[0]-
                        _corrected_corridor_residual(*minus,2.,source=source)[0])/2e-8
                np.testing.assert_allclose(jacobians[arg][:,:,k],actual,rtol=2e-5,atol=1e-4)

    def test_phase_is_not_fixed_to_spline_parameter(self):
        x=np.array([[.0035,0.,0.]])
        delta=np.array([[.004,0.,0.]])
        r,_=_edge_corridor_residual(x,np.eye(3)[None],np.zeros((1,3)),delta,
            np.array([.004**2]),np.zeros(1),np.zeros(1),1.)
        np.testing.assert_allclose(r,0.,atol=1e-10)
    def test_independent_original_validator_remains_strict(self):
        ref=np.array([[0.,0.,0.,0.,0.,0.,1.],[.004,0.,0.,0.,0.,0.,1.]])
        check=hole_sample_validator(ref,np.zeros(2))
        check(0,.5,None,np.array([.002,.0005,0.]),np.eye(3))
        with self.assertRaises(PlanRejected):
            check(0,.5,None,np.array([.002,.000501,0.]),np.eye(3))


if __name__=='__main__':
    unittest.main()
