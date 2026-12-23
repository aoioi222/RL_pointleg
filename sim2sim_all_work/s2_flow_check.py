"""Closed-loop kinematic test for the S2 mission. No MuJoCo, collision or policy claims."""
import argparse
import csv
import math
from pathlib import Path

from s2_course import CourseFSM, Observation, ROUTE, SPAWN


def replay(trace=None, dt=0.02, deadline=180.):
    available = {item.variant or item.skill for item in ROUTE} | {item.skill for item in ROUTE}
    fsm = CourseFSM(available_skills=available)
    x, y, yaw = SPAWN
    vx = vy = wz = 0.
    events = []
    phases = []
    for k in range(int(deadline / dt) + 1):
        t = k * dt
        leg = fsm.leg
        # This plant injects contact/action-success evidence; physical mode must measure it.
        mock_evidence = frozenset(leg.evidence) | {'action_done'}
        d = fsm.step(Observation(x=x, y=y, yaw=yaw, vx=vx, vy=vy, wz=wz,
                                 stable=True, evidence=mock_evidence))
        if not phases or phases[-1] != d.phase:
            phases.append(d.phase)
        key = (d.phase, d.status)
        if not events or events[-1][1:3] != key:
            events.append((round(t,3), *key, round(x,3),round(y,3),round(yaw,3)))
        if d.status in ('COMPLETE','BLOCKED'):
            break
        bx, by, turn = d.command
        if leg.triggered and d.status in ('TRIGGER', 'WAIT_EVIDENCE'):
            # Idealized triggered actuator: move towards its landing target, not a teleport.
            dx, dy, angle = d.target
            ex, ey = dx-x, dy-y
            scale = min(3., 0.8/max(1e-9,math.hypot(ex,ey)))
            vx, vy = ex*scale, ey*scale
            wz = max(-1.5,min(1.5,3.*math.remainder(angle-yaw,2*math.pi)))
        else:
            vx = math.cos(yaw)*bx - math.sin(yaw)*by
            vy = math.sin(yaw)*bx + math.cos(yaw)*by
            wz = turn
        x += vx*dt; y += vy*dt; yaw=math.remainder(yaw+wz*dt,2*math.pi)
    if trace:
        with Path(trace).open('w', newline='', encoding='utf-8') as f:
            out=csv.writer(f); out.writerow(('sim_s','phase','status','world_x','world_y','yaw_rad')); out.writerows(events)
    ok = d.status=='COMPLETE' and phases == [leg.phase for leg in ROUTE]
    print(f'KINEMATIC_MOCK_ONLY: phases={len(phases)}/{len(ROUTE)} time={t:.2f}s status={d.status} last={d.phase} pose=({x:.3f},{y:.3f},{yaw:.3f}) reason={d.reason}')
    return ok


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--trace',help='event CSV output')
    p.add_argument('--deadline',type=float,default=180.); args=p.parse_args()
    raise SystemExit(0 if replay(args.trace,deadline=args.deadline) else 1)
