"""GpuKinematics (warp kernels, run on warp's CPU device) against MuJoCo: marker and sole-point
positions and their Jacobians (finite differences of MarkerModel.pose) on a model with ball
joints among the IK joints, and on the default profile.

  python tests/test_gpu_kinematics_ball.py [PROFILE ...]   (default: myofullbody + a ball model)
"""
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation as sRot

from mocap2myo import ik
from mocap2myo import ik_gpu


def ball_model():
  """MyoFullBody with each shoulder's three hinges (elv_angle, shoulder_elv, shoulder_rot)
  replaced by one ball joint at the shoulder: a model with ball IK joints, built here."""
  import mujoco
  from mocap2myo import profile as P
  prof = P.load("myofullbody")
  spec = prof.spec()
  for s in "rl":
    js = [spec.joint(f"{n}_{s}") for n in ("elv_angle", "shoulder_elv", "shoulder_rot")]
    body, pos = js[0].parent, np.array(js[0].pos)
    for j in js:
      for e in list(spec.equalities):  # couplings that name these joints go with them
        if j.name in (e.name1, e.name2):
          spec.delete(e)
      spec.delete(j)
    body.add_joint(name=f"shoulder_ball_{s}", type=mujoco.mjtJoint.mjJNT_BALL, pos=pos,
                   range=[0, 2.5], limited=mujoco.mjtLimited.mjLIMITED_TRUE)
  return prof, spec


def check(mm, rng, n=8, h=1e-6):
  gk = ik_gpu.GpuKinematics(mm, device="cpu")
  worst_p = worst_j = 0.0
  for _ in range(n):
    x = np.r_[rng.normal(size=3) * 0.1 + [0, 0, 1], np.zeros(3),
              mm.lo + rng.random(len(mm.lo)) * (mm.hi - mm.lo)]
    for k, a, r0, lim in mm.balls:
      v = rng.normal(size=3)
      x[6 + k:9 + k] = v / np.linalg.norm(v) * rng.uniform(0, min(lim, 0.95 * np.pi))
    qroot = sRot.random(random_state=rng.integers(1 << 30)).as_quat()[[3, 0, 1, 2]]
    q = mm.pose(x, qroot)
    Rr = sRot.from_quat(q[[4, 5, 6, 3]]).as_matrix()
    t = dict(dtype=torch.float64)
    pts, jac = gk.fk(torch.tensor(x[None, :3], **t), torch.tensor(Rr[None], **t),
                     torch.tensor(x[None, 6:], **t), torch.zeros(1, dtype=torch.int32))
    pts, jac = pts[0].numpy(), jac[0].numpy()  # [npt, 3], [npt, 3, nx]

    def world(xx):
      qq = mm.pose(xx, qroot)
      mk = mm.markers(qq)
      return np.r_[mk, mm.foot_points()]
    ref = world(x)
    act = np.r_[mm.active, np.ones(len(mm.fp_body), bool)]
    worst_p = max(worst_p, np.abs(pts[act] - ref[act]).max())
    for c in range(6, len(x)):
      xp, xm = x.copy(), x.copy()
      xp[c] += h
      xm[c] -= h
      fd = (world(xp) - world(xm)) / (2 * h)
      worst_j = max(worst_j, np.abs(jac[act, :, c] - fd[act]).max())
  return worst_p, worst_j


if __name__ == "__main__":
  rng = np.random.default_rng(0)
  names = sys.argv[1:] or ["myofullbody", "ball"]
  for name in names:
    if name == "ball":
      prof, spec = ball_model()
      # the same profile on the edited spec, the shoulders' hinges replaced by the balls
      prof.spec = lambda spec=spec: spec
      prof.ik_cfg["joints"] = [j for j in prof.ik_cfg["joints"]
                               if not j.startswith(("elv_angle", "shoulder_elv", "shoulder_rot"))] \
          + ["shoulder_ball_r", "shoulder_ball_l"]
      prof.ik_cfg.pop("smooth_gated", None)
      mm = ik.MarkerModel(prof, "soma_bvh")
    else:
      mm = ik.MarkerModel(name, "soma_bvh")
    p, j = check(mm, rng)
    print(f"{name}: balls {mm.ball_joints}; max |point - MuJoCo| {p:.2e} m, "
          f"max |Jacobian - finite difference| {j:.2e}")
    assert p < 1e-10 and j < 1e-6, (p, j)
  print("ok")
