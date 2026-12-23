"""Cross-check lightweight simulator against the repository's motion-control route and MJCF."""
import ast
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
import sys

SIM = Path(__file__).resolve().parent
sys.path.insert(0,str(SIM))
from s2_course import ROUTE, SPAWN


class SourceContracts(unittest.TestCase):
    def test_layout(self):
        scene = ET.parse(SIM/'terrain/scene_terrain.xml')
        body = scene.find(".//body[@name='gap_assembly']")
        start = body.find("site[@name='start_2']")
        origin = list(map(float,body.get('pos').split()))
        local = list(map(float,start.get('pos').split()))
        self.assertEqual(tuple(a+b for a,b in zip(origin,local))[:2], SPAWN[:2])
        self.assertEqual(ROUTE[-1].points[-1][:2], SPAWN[:2])

    def test_ros_mission_contract(self):
        core = SIM.parents[2]/'real/sim2real_pointleg/src/pointleg_mission/pointleg_mission/core.py'
        if not core.is_file():
            self.skipTest('ROS deployment sibling absent in this checkout')
        # Read only route literals, do not import the ROS deployment workspace.
        module = ast.parse(core.read_text(encoding='utf-8-sig'))
        node = next(s.value for s in module.body if isinstance(s,ast.Assign) and
                    any(isinstance(t,ast.Name) and t.id=='ROUTE' for t in s.targets))
        expected=[]
        for item in node.elts:
            args=[ast.literal_eval(arg) for arg in item.args]
            if item.func.id=='approach':
                expected.append(('approach_'+args[0],'FLAT','',('at_'+args[0],)))
            else:
                phase, skill, evidence, *variant=args
                expected.append((phase,skill,variant[0] if variant else '',evidence))
        self.assertEqual([(leg.phase,leg.skill,leg.variant,leg.evidence) for leg in ROUTE],expected)


if __name__=='__main__':
    unittest.main()
