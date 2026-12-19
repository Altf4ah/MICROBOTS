"""
Phase 2, step 1-2: one chamfered hexagonal drum in MuJoCo, rolling with an
internal pendulum, and a precision test.

Run:   pip install mujoco numpy
       python drum_phase2.py              # headless roll test, prints a table
       python drum_phase2.py --view       # watch one 6-step roll in the viewer
       python drum_phase2.py --trials 50  # more random trials

Geometry (SI units): 4 cm across corners, 4 cm long along the axis (y).
The drum sits flat-side-down. One roll step = one 60 degree turn = the
centre moves one side length (= circumradius R = 2 cm).

Rolling gait: a heavy bob hangs on a hinge at the drum axis. The motor swings
the bob forward, the centre of mass moves past the front bottom edge, the drum
tips over onto the next flat side. When the drum reaches the target angle the
bob is lowered and the drum settles. Nothing else is needed: no cone bending.

Status: written without being able to run MuJoCo here. Expect to tune the
numbers in PARAMS (bob mass, arm length, motor limit, lead angle).
"""
import argparse, csv, math, random, sys
import numpy as np
import mujoco

R = 0.02            # circumradius (m)
HALF_LEN = 0.02     # half length along axis
CHAMFER = 0.003
APOTHEM = R * math.sqrt(3) / 2

PARAMS = dict(
    shell_mass=0.004,     # kg
    bob_mass=0.036,       # kg
    arm=0.015,            # m, hinge to bob
    motor_limit=0.0046,    # N m, close to the bob's own weight torque so the motor cannot kick the shell
    kp=0.4,
    kv=0.02,
    friction=1.0,
    forward_deg=70.0,     # how far the bob is swung forward
    lead_rad=0.12,        # lower the bob this early before the target angle
)


def hex_vertices():
    """Chamfered hex prism, axis along y. Convex hull is built by MuJoCo."""
    v = []
    for s in (-1, 1):
        for i in range(6):
            a = math.pi / 3 * i
            v.append((R * math.cos(a), s * (HALF_LEN - CHAMFER), R * math.sin(a)))
            rr = R - CHAMFER * 1.2
            v.append((rr * math.cos(a), s * HALF_LEN, rr * math.sin(a)))
    return " ".join(f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in v)


def build_xml(p):
    return f"""
<mujoco model="hex_drum">
  <option timestep="0.0005" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <asset><mesh name="hexdrum" vertex="{hex_vertices()}"/></asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="{p['friction']} 0.005 0.0001"/>
    <body name="drum" pos="0 0 {APOTHEM + 0.0003}">
      <freejoint name="root"/>
      <geom name="shell" type="mesh" mesh="hexdrum" mass="{p['shell_mass']}"
            friction="{p['friction']} 0.005 0.0001" condim="4"/>
      <body name="bob" pos="0 0 0">
        <joint name="pend" type="hinge" axis="0 1 0" damping="0.0008" limited="false"/>
        <geom type="sphere" size="0.004" pos="0 0 {-p['arm']}" mass="{p['bob_mass']}"
              contype="0" conaffinity="0" rgba="0.9 0.3 0.2 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="motor" joint="pend" kp="{p['kp']}" kv="{p['kv']}"
              ctrllimited="false" forcerange="{-p['motor_limit']} {p['motor_limit']}"/>
  </actuator>
</mujoco>
"""


def body_angle(d):
    """Rotation of the drum about +y; positive = rolling toward +x."""
    m = d.xmat[1]  # body 1 = drum
    return math.atan2(m[2], m[0])


class Roller:
    def __init__(self, p):
        self.p = p
        self.m = mujoco.MjModel.from_xml_string(build_xml(p))
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.theta = 0.0      # unwrapped angle
        self._last = body_angle(self.d)
        self.pend_q = self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, "pend")]

    def update_angle(self):
        a = body_angle(self.d)
        da = (a - self._last + math.pi) % (2 * math.pi) - math.pi
        self.theta += da
        self._last = a

    def command_world_angle(self, psi):
        """Place the bob at world angle psi (0 = hanging down, negative = forward)."""
        self.d.ctrl[0] = psi - self.theta

    def step(self, n=1, viewer=None):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            self.update_angle()
        if viewer is not None:
            viewer.sync()

    def roll(self, n_steps, viewer=None, timeout=4.0, log=False):
        """Roll n 60-degree steps toward +x. Returns (ok, info)."""
        p = self.p
        fwd = -math.radians(p["forward_deg"])
        x0 = self.d.qpos[0]
        for k in range(1, n_steps + 1):
            target = k * math.pi / 3
            t0 = self.d.time
            # push phase: bob forward until close to the target angle
            while self.theta < target - p["lead_rad"]:
                self.command_world_angle(fwd)
                self.step(4, viewer)
                if self.d.time - t0 > timeout:
                    return False, f"stuck before step {k}"
            # settle phase: bob hangs, wait for rest
            t1 = self.d.time
            while True:
                self.command_world_angle(0.0)
                self.step(4, viewer)
                w = np.linalg.norm(self.d.qvel[3:6])
                if abs(self.theta - target) < 0.12 and w < 0.4 and self.d.time - t1 > 0.25:
                    if log:
                        print(f"step {k}: theta={math.degrees(self.theta):7.1f} deg  dx={(self.d.qpos[0]-x0)*100:6.2f} cm  expected={k*R*100:5.2f} cm")
                    break
                if self.d.time - t1 > timeout:
                    return False, f"no settle at step {k} (theta err {self.theta - target:+.2f})"
        dx = self.d.qpos[0] - x0
        dy = self.d.qpos[1]
        return True, dict(dx=dx, dy=dy, expected=n_steps * R, theta_err=self.theta - n_steps * math.pi / 3)


def trial(seed, n_steps=6, **over):
    rng = random.Random(seed)
    p = dict(PARAMS)
    p.update(over)
    p["friction"] = rng.uniform(0.5, 1.3)
    p["bob_mass"] *= rng.uniform(0.9, 1.1)
    p["shell_mass"] *= rng.uniform(0.9, 1.1)
    r = Roller(p)
    ok, info = r.roll(n_steps)
    return p, ok, info


def sweep(fine=False):
    """Find motor strength / bob lead / swing angle that rolls cleanly (friction 1.0)."""
    print("motor_limit lead_rad fwd_deg  result")
    best = None
    mls = (0.0034, 0.0037, 0.004, 0.0043, 0.0046) if fine else (0.004, 0.006, 0.008, 0.012, 0.02)
    leads = (0.0, 0.05, 0.1, 0.15, 0.2) if fine else (0.1, 0.25, 0.4, 0.6)
    fwds = (70,) if fine else (70, 85)
    for ml in mls:
        for lead in leads:
            for fwd in fwds:
                p = dict(PARAMS)
                p.update(motor_limit=ml, lead_rad=lead, forward_deg=fwd)
                ok, info = Roller(p).roll(6)
                if ok:
                    err = abs(info["dx"] - info["expected"]) / R
                    print(f"{ml:<11} {lead:<8} {fwd:<8} dx={info['dx']*100:6.2f} cm  err={err:.2f} R")
                    if best is None or err < best[0]:
                        best = (err, ml, lead, fwd)
                else:
                    print(f"{ml:<11} {lead:<8} {fwd:<8} {info}")
    if best:
        print(f"\nBest: motor_limit={best[1]}, lead_rad={best[2]}, forward_deg={best[3]} (error {best[0]:.2f} R). Put these in PARAMS.")


def calib():
    """Pick the bob-lowering point that removes the steady overshoot, over varied friction/mass."""
    print("lead_rad  mean_err_cm  spread_cm  passes/12")
    best = None
    for lead in (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.15):
        errs, good = [], 0
        for s in range(12):
            p, ok, info = trial(s, 6, lead_rad=lead)
            if ok:
                e = info["dx"] - info["expected"]
                errs.append(e)
                good += abs(e) / R < 0.15
        if errs:
            mean, sd = float(np.mean(errs)) * 100, float(np.std(errs)) * 100
            print(f"{lead:<9} {mean:+8.2f}     {sd:6.2f}     {good}/12   (completed {len(errs)}/12)")
            key = (-good, abs(mean))
            if best is None or key < best[0]:
                best = (key, lead)
        else:
            print(f"{lead:<9} no completed rolls")
    if best:
        print(f"\nBest lead_rad = {best[1]}. Put it in PARAMS.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--log", action="store_true", help="print every roll step")
    ap.add_argument("--sweep", action="store_true", help="search motor and timing settings")
    ap.add_argument("--fine", action="store_true", help="fine sweep around the best settings")
    ap.add_argument("--calib", action="store_true", help="remove steady overshoot over varied trials")
    a = ap.parse_args()
    if a.calib:
        calib()
        return
    if a.sweep or a.fine:
        sweep(fine=a.fine)
        return
    if a.log:
        ok, info = Roller(dict(PARAMS)).roll(a.steps, log=True)
        print(ok, info)
        return

    if a.view:
        import mujoco.viewer
        r = Roller(dict(PARAMS))
        with mujoco.viewer.launch_passive(r.m, r.d) as v:
            ok, info = r.roll(a.steps, viewer=v)
            print(ok, info)
            while v.is_running():
                r.step(10, v)
        return

    rows, good = [], 0
    for s in range(a.trials):
        p, ok, info = trial(s, a.steps)
        if ok:
            err = abs(info["dx"] - info["expected"]) / R
            side = abs(info["dy"]) / R
            passed = err < 0.15 and side < 0.15
            good += passed
            rows.append([s, f"{p['friction']:.2f}", "ok", f"{info['dx']*100:.2f}", f"{info['expected']*100:.2f}", f"{err:.3f}", f"{side:.3f}", passed])
        else:
            rows.append([s, f"{p['friction']:.2f}", "fail", "-", "-", "-", "-", info])
    print("seed friction status dx_cm expected_cm err_R side_R pass")
    for r in rows:
        print(*r)
    print(f"\nPrecise rolls: {good}/{a.trials}  ({a.steps} steps each, pass = within 0.15 R of target)")
    with open("roll_results.csv", "w", newline="") as f:
        csv.writer(f).writerows([["seed", "friction", "status", "dx_cm", "expected_cm", "err_R", "side_R", "pass"]] + rows)
    print("Saved roll_results.csv")


if __name__ == "__main__":
    main()