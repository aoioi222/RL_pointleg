"""Offline gates and route regressions; synthetic poses are not physics validation."""
import math
import unittest
from dataclasses import replace
from s2_course import CourseFSM, Observation, ROUTE, SPAWN, ZERO, UNTRAINED


def obs(p, evidence=()):
    return Observation(*p,0.,0.,0.,True,frozenset(evidence))


class S2Tests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(len(ROUTE),22)
        self.assertEqual(len({p.phase for p in ROUTE}),22)
        self.assertEqual(SPAWN,(-5.95,-1.90,math.pi/2))
        self.assertEqual(ROUTE[-1].points[-1][:2],SPAWN[:2])
        self.assertEqual(ROUTE[11].points[-1][:2],(5.39,1.55))
        self.assertEqual(ROUTE[-2].points[-1][:2],(-4.79,-1.90))
        for leg in ROUTE:
            for x,y,_ in leg.points:
                self.assertTrue(-7<x<7 and -3<y<3)

    def test_spawn_and_finite(self):
        f=CourseFSM({'SLOPE_DOWN'})
        for o in (obs((0,0,0)),replace(obs(SPAWN),vx=.4),replace(obs(SPAWN),stable=False)):
            self.assertEqual(f.step(o).status,'SETTLE')
        self.assertEqual(f.step(replace(obs(SPAWN),yaw=math.nan)).status,'BLOCKED')
        for _ in range(150):
            self.assertEqual(f.step(obs(SPAWN)).status,'TRACK')
        self.assertEqual(f.phase,'leave_s2')

    def test_exit_requires_pose_and_velocity_and_evidence(self):
        f=CourseFSM({'SLOPE_DOWN','FLAT','pit_in'})
        f.step(obs(SPAWN)); p=obs(f.leg.points[-1],f.leg.evidence)
        for bad in (replace(p,stable=False),replace(p,vy=.20),replace(p,wz=.25)):
            self.assertEqual(f.step(bad).status,'SETTLE')
        self.assertEqual(f.step(replace(p,yaw=0)).status,'TRACK')
        self.assertEqual(f.step(replace(p,evidence=frozenset())).status,'WAIT_EVIDENCE')
        self.assertEqual(f.step(p).status,'ADVANCED')
        self.assertEqual(f.step(obs(f.leg.points[-1])).status,'ADVANCED')
        denied=f.step(obs(ROUTE[1].points[-1]))
        self.assertEqual((denied.status,denied.command),('BLOCKED',ZERO)); self.assertIn('pit_out',denied.reason)

    def test_full_synthetic_and_no_retrigger(self):
        f=CourseFSM({p.skill for p in ROUTE}|UNTRAINED)
        f.step(obs(SPAWN))
        for i,leg in enumerate(ROUTE):
            self.assertEqual(f.phase,leg.phase)
            if leg.triggered:
                launch=obs(ROUTE[i-1].points[-1]); self.assertEqual(f.step(replace(launch,wz=.4)).status,'SETTLE')
                self.assertEqual(f.step(launch).status,'TRIGGER')
                self.assertEqual(f.step(launch).status,'WAIT_EVIDENCE')
                self.assertEqual(f.step(obs(leg.points[-1],leg.evidence)).status,'WAIT_EVIDENCE')
            for pt in leg.points[:-1]:
                self.assertEqual(f.step(obs(pt)).status,'TRACK')
            d=f.step(obs(leg.points[-1],(*leg.evidence,'action_done')))
            self.assertEqual(d.status,'COMPLETE' if i==21 else 'ADVANCED')
        self.assertEqual(f.step(obs(SPAWN)).status,'COMPLETE')


if __name__=='__main__':
    unittest.main()
