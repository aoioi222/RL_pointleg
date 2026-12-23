"""Run the S2 FSM against native MuJoCo, without a ROS graph or synthetic progress."""
import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
# Each actor uses its own task's training observations, command and position action.
BINDINGS = {
    'FLAT': ('1', 'PointLeg-Flat-v0'),
    'SLOPE_DOWN': ('3', 'PointLeg-Slope-v0'),
    'CRAWL': ('4', 'PointLeg-Crawl-v0'),
    'STAIRS_UP': ('5', 'PointLeg-Stairs-v0'),
    'STONES': ('6', 'PointLeg-SteppingStones-v0'),
}


class Measurement:
    def __init__(self, sim, mj, np):
        from pointleg.robot_cfg import BASE_BODY_NAME, FOOT_BODY_NAMES
        self.s, self.mj, self.np = sim, mj, np
        self.b = sim.model.body(BASE_BODY_NAME).id
        self.root = sim.model.body_rootid[self.b]
        self.feet = {sim.model.geom(f'{n}_collision').id for n in FOOT_BODY_NAMES}
        self.seen = set()
        self.phase = None
        self.still_s = 0.

    def sample(self, phase):
        from s2_course import Observation
        s, mj, np = self.s, self.mj, self.np
        d, m = s.mj_data, s.model
        if self.phase != phase:
            self.seen.clear(); self.phase = phase; self.still_s = 0.
        pos = d.xpos[self.b]; rot = d.xmat[self.b].reshape(3,3)
        vel = np.zeros(6); mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,self.b,vel,0)
        if rot[2,2] < math.cos(math.radians(55)) or pos[2] < .10:
            tilt = math.degrees(math.acos(float(np.clip(rot[2,2],-1.,1.))))
            raise RuntimeError(f'fell: phase={phase} t={d.time:.2f}s xyz={pos.round(3).tolist()} tilt={tilt:.1f}deg')
        if not (-7 <= pos[0] <= 7 and -3 <= pos[1] <= 3):
            raise RuntimeError('base left arena')
        on = {}; force = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]; a,b = int(c.geom1),int(c.geom2)
            if a in self.feet: foot,terrain,sgn = a,b,-1
            elif b in self.feet: foot,terrain,sgn = b,a,1
            else: continue
            if m.body_rootid[m.geom_bodyid[terrain]] == self.root: continue
            mj.mj_contactForce(m,d,i,force)
            if force[0] > 1. and sgn*c.frame[2] > .5:
                on.setdefault(m.geom(terrain).name,set()).add(foot)
        feet = set().union(*on.values()) if on else set()
        self.seen.update(on)
        evidence = set()
        if on.get('arena_floor') == self.feet and 'ramp' in self.seen:
            evidence.add('slope_bottom')
        if on.get('arena_floor') == self.feet and pos[0] < d.geom('frame_crossbar_0').xpos[0] - .45:
            evidence.add('clear_frame')
        if {'stair_low','stair_middle','stairs_platform'} <= self.seen and on.get('stairs_platform') == self.feet:
            evidence.update(('all_treads_contacted','stairs_platform'))
        if s.stepping is not None:
            if s.stepping.failed or s.stepping.settle_timed_out: raise RuntimeError('stepping replay failed')
            if s.stepping.finished and on.get('stones_exit_platform') == self.feet:
                evidence.update(('all_stones_contacted','end_platform'))
        still = len(feet)>=3 and np.linalg.norm(vel[3:])<.13 and np.linalg.norm(vel[:3])<.50 and rot[2,2]>.88
        self.still_s = self.still_s+s.control_dt if still else 0.
        return Observation(x=float(pos[0]),y=float(pos[1]),yaw=math.atan2(rot[1,0],rot[0,0]),
                           vx=float(vel[3]),vy=float(vel[4]),wz=float(vel[2]),stable=self.still_s>=.12,
                           evidence=frozenset(evidence))


def run(args):
    import mujoco
    import numpy as np
    import torch
    from pointleg_sim2sim import PointLegSimulation, load_policy, MULTI_POLICY_FILES
    from s2_course import CourseFSM, SPAWN
    available = {k for k,(slot,_) in BINDINGS.items() if (args.policy_dir/MULTI_POLICY_FILES[slot]).is_file()}
    if 'SLOPE_DOWN' not in available: raise RuntimeError('missing slope checkpoint in '+str(args.policy_dir))
    fsm = CourseFSM(available_skills=available)
    sim = PointLegSimulation(BINDINGS['SLOPE_DOWN'][1], args.scene)
    # Initial conditions once, before the first physical step; never reset inside the run.
    if '2' not in sim.spawn_sites: raise ValueError('missing start_2 site')
    platform, _ = sim.spawn_sites['2']
    if not np.allclose(platform[:2],SPAWN[:2],atol=.005): raise ValueError('S2 route and scene disagree')
    yaw = SPAWN[2]
    rot = np.array([[math.cos(yaw),-math.sin(yaw),0],[math.sin(yaw),math.cos(yaw),0],[0,0,1.]])
    sim.spawn_sites['2'] = (platform,rot.ravel()); sim.spawn_slot='2'; sim.reset()
    measured = Measurement(sim,mujoco,np)
    actors = {}; active=None; last_phase=None; since=0.; last_log=None
    from threading import Event
    started = Event()
    ctx = nullcontext(None)
    if not args.headless:
        import glfw
        import mujoco.viewer as viewer_api
        def on_key(key):
            if key in (glfw.KEY_ENTER, glfw.KEY_KP_ENTER):
                started.set()
        ctx = viewer_api.launch_passive(sim.model,sim.mj_data,key_callback=on_key)
    with ctx as viewer, torch.inference_mode():
        if viewer is not None:
            viewer.cam.distance=9.; viewer.cam.elevation=-55; viewer.cam.azimuth=90
            viewer.cam.lookat[:]=(0,0,0)
            print('S2 ready. Focus the MuJoCo window and press Enter to start.',flush=True)
            while viewer.is_running() and not started.is_set():
                viewer.sync()
                started.wait(.03)
            if not viewer.is_running():
                return 0
        else:
            try:
                input('S2 ready. Press Enter in this terminal to start: ')
            except EOFError:
                raise RuntimeError('no terminal input; simulation was not started')
        while viewer is None or viewer.is_running():
            start=time.monotonic(); t=sim.mj_data.time
            if t>=args.duration: raise RuntimeError(f'simulation time limit at {t:.2f}s, phase={fsm.phase}')
            if fsm.phase!=last_phase: last_phase=fsm.phase; since=t
            if t-since>=args.phase_timeout: raise RuntimeError(f'phase timeout at {t:.2f}s, phase={fsm.phase}')
            obs=measured.sample(fsm.phase); dec=fsm.step(obs)
            if (dec.phase,dec.status)!=last_log:
                print(f't={t:.2f} {dec.phase} {dec.status} skill={dec.skill} xy=({obs.x:.2f},{obs.y:.2f}) {dec.reason}',flush=True)
                last_log=dec.phase,dec.status
            if dec.status=='BLOCKED': raise RuntimeError(f'{dec.phase}: {dec.reason}')
            if dec.status=='COMPLETE': return 0
            if dec.status=='TRIGGER': raise RuntimeError('no validated triggered policy: '+dec.variant)
            skill=active if dec.status=='ADVANCED' and active is not None else dec.skill
            if skill not in available: raise RuntimeError(f'{dec.phase}: unavailable {skill}/{dec.variant}')
            slot,task=BINDINGS[skill]
            if active!=skill:
                sim.switch_task(task,transition=active is not None)
                if skill not in actors:
                    actors[skill]=load_policy(args.policy_dir/MULTI_POLICY_FILES[slot],task,sim.obs_dim)
                if sim.stepping is not None: sim.configure_stepping_policy(actors[skill])
                active=skill
            cmd=dec.command if not sim.in_transition else (0.,0.,0.)
            if sim.stepping is not None: cmd=(sim.stepping.command(cmd[0]),0.,0.)
            sim.command[0]=torch.tensor(cmd,dtype=torch.float32)
            obs_tensor=sim.observe()
            # At rest, the task action manager maps zero residual to the trained standing pose.
            # Use the simulated position actuators, never edit the measured pose or velocity.
            stand = dec.status in {'SETTLE','WAIT_EVIDENCE','ADVANCED'} and sim.stepping is None
            action=torch.zeros((1,12)) if stand else actors[active](obs_tensor)
            sim.step(action)
            if viewer is not None:
                viewer.sync(); time.sleep(max(0.,sim.control_dt-(time.monotonic()-start)))
        raise RuntimeError('viewer closed; incomplete mission')


def main(argv=None):
    p=argparse.ArgumentParser(description='S2 autonomous native MuJoCo (point-foot); --manual selects manual mode')
    p.add_argument('--headless',action='store_true'); p.add_argument('--duration',type=float,default=180.)
    p.add_argument('--phase-timeout',type=float,default=30.); p.add_argument('--scene',type=Path,default=HERE/'terrain/scene_terrain.xml')
    p.add_argument('--policy-dir',type=Path,default=HERE/'policy/optical_policy')
    args=p.parse_args(argv)
    if not 0<args.duration<=180 or not math.isfinite(args.phase_timeout) or args.phase_timeout<=0: p.error('invalid duration/phase timeout')
    try: return run(args)
    except (RuntimeError,ValueError,KeyError,FileNotFoundError,ImportError) as exc:
        print('S2 STOP:',exc,file=sys.stderr,flush=True); return 2
