import os
import unittest
from unittest.mock import patch
import numpy as np

import test_at4_planner as fixtures
from AT4_Planner import prepare, schedule_paint_only, PlanRejected
from Aubo_Batch import check_at4


class BatchTests(unittest.TestCase):
    def test_clock_and_joint_parity(self):
        f=fixtures.AT4Tests()
        f.setUp()
        def run(serial,batch):
            items=prepare([f.atx_group(1,.72)],f.model,f.limits,f.settings,lambda:None)
            schedule_paint_only(items,f.model,f.limits,f.settings,serial,
                                ik=fixtures.exact_ik,collision_batch=batch)
        expected=[]
        actual=[]
        def collect(points):
            self.assertLessEqual(len(points),128)
            actual.extend(np.r_[x,q] for x,q in points)
            return [True]*len(points)
        run(lambda x,q: expected.append(np.r_[x,q]) is None,None)
        run(self.fail,collect)
        self.assertGreater(len(actual),1)
        np.testing.assert_array_equal(expected,actual)
        with self.assertRaisesRegex(PlanRejected,"Moving scene rejected"):
            run(self.fail,lambda points:[False]*len(points))

    def test_moving_samples(self):
        samples=[(.8+i*.0003,np.full(6,i)) for i in range(4517)]
        refs=[]
        def serial(x,q):
            refs.append(x)
            return q[0]!=205
        def batch(q,delta):
            np.testing.assert_allclose(delta[:,1],-.0003*np.arange(len(q)),atol=1e-15)
            return (q[:,0]!=205).astype(int),min(4,len(q))
        flags=[]
        with patch.dict(os.environ,AUBO_AT4_COMPARE="0"):
            for i in range(0,len(samples),128):
                flags.extend(check_at4(samples[i:i+128],[0,-1,0],batch,serial,lambda:None))
        self.assertEqual(len(refs),72)
        self.assertEqual(len(flags),4517)
        self.assertEqual(np.flatnonzero(np.logical_not(flags)).tolist(),[205])

    def test_malformed_and_compare(self):
        points=[(i,np.zeros(6)) for i in range(3)]
        with patch.dict(os.environ,AUBO_AT4_COMPARE="1"):
            for result in ([1,0,1],[1,1],[1,2,1]):
                with self.assertRaises(RuntimeError):
                    check_at4(points,[1,0,0],lambda *_:(result,2),lambda *_:True,lambda:None)
