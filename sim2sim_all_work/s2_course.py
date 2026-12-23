"""Measured-state S2 route in metres and radians. No ROS/MuJoCo dependency.

Coordinates reference rc_mjlab/sim2sim/terrain/scene_terrain.xml (body transforms
included); this is its training layout, not a survey of the final competition arena.
Phase, skill and evidence names mirror pointleg_mission/core.py. Body +X forward,
world +X east, +Y north. The legacy wheel-leg nav runner's 16-axis policy and its
optional pi heading correction are not used. Points are base-centre guidance,
not foot targets, jump trajectories, collision certificates or scoring evidence.

Supply current phase-scoped contact/geometry evidence from the physical runner.
Action adapters consume the single TRIGGER edge and own flight through landing;
zero command during the wait is a navigation suggestion, not a motor command.
"""
from dataclasses import dataclass
from math import atan2, cos, hypot, isfinite, pi, sin

E, N, W, S = 0., pi / 2, pi, -pi / 2
SPAWN = (-5.95, -1.90, N)
ZERO = (0., 0., 0.)


@dataclass(frozen=True)
class Leg:
    phase: str
    skill: str
    points: tuple
    evidence: tuple
    variant: str = ''

    @property
    def triggered(self):
        return self.skill in {'TRANSITION', 'WALL', 'GAP'}


def approach(name, *points):
    return Leg('approach_' + name, 'FLAT', points, ('at_' + name,))


ROUTE = (
    Leg('leave_s2','SLOPE_DOWN',((-5.95,-.23,N),),('slope_bottom',)),
    approach('pit',(-5.85,-.04,N)),
    Leg('pit_in','TRANSITION',((-5.85,.72,N),),('inside_pit',),'pit_in'),
    Leg('pit_traverse','ROUGH',((-5.85,1.80,N),(-4.75,1.84,E)),('fill_a','fill_b','pit_exit_inside')),
    Leg('pit_out','TRANSITION',((-3.98,1.84,E),),('outside_pit',),'pit_out'),
    approach('bridge',(-3.94,1.55,E)),
    Leg('bridge','BRIDGE',((-.15,1.55,E),),('opposite_short_edge',)),
    approach('wall',(.45,1.55,E)),
    Leg('wall','WALL',((1.50,1.55,E),),('over_wall','far_side')),
    approach('stones',(1.90,1.55,E)),
    Leg('stones_up','TRANSITION',((2.69,1.55,E),),('start_platform',),'stones_up'),
    Leg('stones','STONES',((5.39,1.55,E),),('all_stones_contacted','end_platform')),
    Leg('stones_down','TRANSITION',((6.18,1.55,E),),('left_end_platform',),'stones_down'),
    approach('slalom',(6.25,.73,S),(5.90,.30,S)),
    Leg('slalom','SLALOM',((5.56,-.10,S),(6.24,-1.00,S),(6.20,-2.20,W),
                           (5.02,-1.54,W),(4.10,-2.24,W),(3.20,-1.54,W),
                           (2.80,-1.90,W)),('all_poles_ordered','three_zones')),
    approach('crawl',(2.16,-1.88,W)),
    Leg('crawl','CRAWL',((.59,-1.88,W),),('clear_frame',)),
    approach('tire',(.15,-1.75,W)),
    Leg('tire','TIRE',((-2.86,-1.75,W),),('opposite_short_edge',)),
    approach('stairs',(-3.32,-1.90,W)),
    Leg('stairs','STAIRS_UP',((-4.79,-1.90,W),),('all_treads_contacted','stairs_platform')),
    Leg('return_s2','GAP',((SPAWN[0],SPAWN[1],W),),('across_gap','whole_body_in_s2')),
)

# These are training candidates, not validation/acceptance on the robot.
CANDIDATES = frozenset({'FLAT','SLOPE_DOWN','BRIDGE','STAIRS_UP','CRAWL','STONES'})
UNTRAINED = frozenset({'pit_in','pit_out','stones_up','stones_down'})


@dataclass(frozen=True)
class Observation:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    wz: float
    stable: bool
    evidence: frozenset = frozenset()


@dataclass(frozen=True)
class Decision:
    phase: str
    skill: str
    variant: str
    command: tuple
    status: str
    target: tuple
    reason: str = ''


def angle(d):
    return atan2(sin(d), cos(d))


class CourseFSM:
    """One observation per control update. No clocks or automatic bypass.

    available_skills explicitly opts into implemented SIM adapters, not PT names.
    Accept transition variants independently; both ingress and egress must exist.
    New instances reset all gates. No cross-phase evidence cache is maintained.
    """
    def __init__(self, available_skills=()):
        self.available_skills = frozenset(available_skills)
        self.index = self.point_index = 0
        self.started = self.triggered = self.complete = False

    @property
    def leg(self):
        return ROUTE[self.index]

    @property
    def phase(self):
        return self.leg.phase

    def step(self, o):
        leg = self.leg
        goal = leg.points[self.point_index]

        def out(status, cmd=ZERO, reason=''):
            return Decision(leg.phase, leg.skill, leg.variant, cmd, status, goal, reason)

        if self.complete:
            return out('COMPLETE')
        if not all(isfinite(v) for v in (o.x,o.y,o.yaw,o.vx,o.vy,o.wz)):
            return out('BLOCKED',reason='nonfinite measurement')
        if abs(o.x)>7 or abs(o.y)>3:
            return out('BLOCKED',reason='base outside training arena')
        stopped = o.stable and hypot(o.vx,o.vy) <= .10 and abs(o.wz) <= .18
        if not self.started:
            if (hypot(o.x-SPAWN[0],o.y-SPAWN[1])>.15 or
                abs(angle(o.yaw-SPAWN[2]))>.15 or not stopped):
                return out('SETTLE',reason='require stable, north-facing spawn on S2')
            self.started = True
        key = leg.variant or leg.skill
        needs = {key}
        if key == 'pit_in': needs.add('pit_out')
        if key == 'stones_up': needs.add('stones_down')
        missing = needs - self.available_skills
        if missing:
            return out('BLOCKED',reason='no enabled adapter: '+', '.join(sorted(missing)))
        if leg.triggered and not self.triggered:
            entry = ROUTE[self.index-1].points[-1]
            if (hypot(o.x-entry[0],o.y-entry[1])>.14 or abs(angle(o.yaw-entry[2]))>.17
                    or not stopped):
                return out('SETTLE',reason='not stable in launch pose')
            self.triggered = True
            return out('TRIGGER',reason='dispatch once; adapter owns action until settled')
        dx,dy = goal[0]-o.x,goal[1]-o.y
        dist = hypot(dx,dy)
        near = dist <= .080
        final = self.point_index + 1 == len(leg.points)
        err = angle(goal[2]-o.yaw)
        if not leg.triggered and not near:
            err = angle(atan2(dy,dx)-o.yaw)
            speed = min(.32 if leg.skill=='FLAT' else .22,1.25*dist)
            vx = speed * max(0.,cos(err)) if abs(err)<.55 else 0.
            return out('TRACK',(vx,0.,max(-.75,min(.75,2.*err))))
        if not leg.triggered and near and not final:
            self.point_index += 1
            return out('TRACK',reason='intermediate path point reached')
        if not near or abs(err)>.12:
            if leg.triggered:
                return out('WAIT_EVIDENCE',reason='waiting for measured landing pose')
            return out('TRACK',(0.,0.,max(-.55,min(.55,2.*err))))
        if not stopped:
            return out('SETTLE',reason='measured speed/support not settled')
        required = set() if leg.phase.startswith('approach_') else set(leg.evidence)
        if leg.triggered: required.add('action_done')
        missing = required - o.evidence
        if missing:
            return out('WAIT_EVIDENCE',reason='missing: '+', '.join(sorted(missing)))
        if self.index==len(ROUTE)-1:
            self.complete=True
            return out('COMPLETE')
        self.index+=1
        self.point_index=0
        self.triggered=False
        return out('ADVANCED',reason='measured exit and evidence accepted')
