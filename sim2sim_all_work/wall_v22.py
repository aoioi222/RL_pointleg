"""Manual single-wall adapter for the 47-input repeat-jump actor."""
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BANK = HERE / "policy" / "optical_policy"
SOURCE = HERE.parents[1] / "rc_mjlab" / "logs/rsl_rl/pointleg_high_wall/2026-12-19_23-10-30_high_wall_30cm_repeat_v22"
FINAL = BANK / "high_wall_v22_29999.pt"
PREVIEW = BANK / "high_wall_v22_preview_750.pt"


def actor(path, iteration):
    data = torch.load(path, map_location="cpu", weights_only=True)
    info = data.get("infos", {})
    if (data["iter"] != iteration or info.get("high_wall_reward_version") != "repeat-jump-v22"
            or info.get("actor_obs_dim") != 47
            or info.get("high_wall_contract") != {"version":"pointleg-high-wall-v1","height":0.3}):
        raise ValueError(f"Wrong V22 checkpoint: {path}")
    layers = torch.nn.Sequential(torch.nn.Linear(47,512), torch.nn.ELU(), torch.nn.Linear(512,256),
                                 torch.nn.ELU(), torch.nn.Linear(256,128), torch.nn.ELU(), torch.nn.Linear(128,12))
    layers.load_state_dict({k[4:]:v for k,v in data["actor_state_dict"].items() if k.startswith("mlp.")}, strict=True)
    if not all(torch.isfinite(p).all() for p in layers.parameters()):
        raise ValueError("Nonfinite V22 weights")
    return layers.eval().requires_grad_(False)


def load_wall():
    # Only import a completed run. Never modify the live experiment.
    if not FINAL.exists() and (SOURCE / "training_record.json").is_file():
        try:
            record = json.loads((SOURCE / "training_record.json").read_text(encoding="utf8"))
            if record.get("status") == "completed" and record.get("repeat_jump_v22"):
                with tempfile.NamedTemporaryFile(dir=BANK, delete=False) as f:
                    tmp = Path(f.name)
                try:
                    shutil.copyfile(SOURCE / "model_29999.pt", tmp)
                    actor(tmp, 29999)
                    os.replace(tmp, FINAL)
                finally:
                    tmp.unlink(missing_ok=True)
        except (OSError, ValueError, RuntimeError, KeyError, EOFError) as e:
            print("V22 import deferred:", e)
    path = FINAL if FINAL.is_file() else PREVIEW
    print("J = high wall:", path.name)
    return actor(path, 29999 if path == FINAL else 750)


class WallJump:
    def __init__(self, sim):
        self.policy = load_wall()
        self.sim = sim
        self.front = sim.mj_data.geom("wall_main").xpos[0] - sim.model.geom("wall_main").size[0]
        self.center = sim.mj_data.geom("wall_main").xpos[1]
        self.feet = {sim.model.geom(p + "_foot_Link_collision").id for p in ("fl","fr","rl","rr")}
        self.reset()

    def reset(self):
        self.phase = "idle"
        self.landing = None
        self.flying = False

    def measure(self):
        d = self.sim.mj_data
        w,x,y,z = d.qpos[3:7]
        yaw = math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        return self.front-d.qpos[0],d.qpos[1]-self.center,yaw,d.qvel[0]

    def start(self):
        distance, lateral, yaw, speed = self.measure()
        if self.phase != "idle":
            print(f"High wall jump already active: {self.phase}", flush=True)
            return
        if not (0.78 <= distance <= 1.5 and abs(lateral)<0.12 and abs(yaw)<0.18):
            print(f"High wall jump blocked: distance={distance:.2f} m, lateral={lateral:.2f} m, "
                  f"yaw={yaw:.2f} rad. Align before the wall with Ctrl+4.", flush=True)
            return
        self.phase = "approach"
        self.start_time = self.sim.mj_data.time
        print("V22 high wall: approach started", flush=True)

    def action(self, obs, flat):
        d = self.sim.mj_data
        distance, lateral, yaw, speed = self.measure()
        if self.phase == "approach" and distance > 0.92 and d.time-self.start_time < 1.5:
            return flat(obs)
        if self.phase == "approach":
            self.phase = "jump"
            self.start_time = d.time
            print("V22 high wall: jump policy active", flush=True)
        feet = set()
        for c in d.contact:
            for a,b in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                if a in self.feet and self.sim.model.geom_bodyid[b] == 0:
                    feet.add(a)
        if not feet and d.qpos[2] > 0.46:
            self.flying = True
        if self.flying and distance < -0.36 and feet and self.landing is None:
            self.landing = d.time
        if (self.landing is not None and d.time-self.landing >= 0.35 and len(feet)>=2) or d.time-self.start_time>2.5:
            print("V22 -> flat", "timeout" if self.landing is None else "recovery")
            self.reset()
            obs[:,6:9] = 0.
            return flat(obs)
        x = obs.clone()
        x[0,6] = 1.1 if self.landing is None else 0.75
        x[0,7] = float(np.clip(distance,-1,1.5))
        x[0,8] = float(0.5*np.clip(speed,-2,3))
        return self.policy(torch.cat((x, x.new_tensor([[lateral/0.15, yaw/0.16]]).clamp(-2,2)),dim=1))
