"""
Phase 2, step 3 (v2): how sloppy can a docking approach be?

Two hex drums meet end to end. B is fixed. A is pushed toward B along the axis
by a docking piston until the faces touch, then the piston lets go.

Each end face has TWO magnet poles (one either side of centre), so a sideways
offset or a twist creates a restoring force and torque.

Two latch designs:
  plain   two-pole magnets only
  funnel  plus a funnel-and-bump stand-in: once the faces are within 3 mm, a
          centring force (spring, capped) acts at the centre of mass.

Sweep: lateral offset (x) and yaw (rotation about vertical axis).
Pass = lateral error < 0.5 mm, yaw error < 1 degree, faces touching.

Run:  python drum_docking_v2.py
Needs drum_phase2.py in the same folder (drum geometry).
"""
import csv, math
import numpy as np
import mujoco
from drum_phase2 import hex_vertices, APOTHEM, HALF_LEN
from drum_shapes import shape_xml, MODE as SHAPE_MODE

MAGNET = dict(fmax=1.2, d0=0.003, pole=0.008)      # N total, m, m
FUNNEL = dict(kf=600.0, cap=1.5, reach=0.003, kd=10.0)  # N/m, N, m, N s/m (near critical damping)
PISTON = 0.6                                        # N, beats floor friction (0.39 N)
FLOOR_FRICTION = 1.0
DRUM_FRICTION = 0.4        # drum-drum contact uses the larger of the two geoms = 0.4
MASS = 0.04


def build_xml():
    v = hex_vertices()
    return f"""
<mujoco model="dock">
  <option timestep="0.0005" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <asset><mesh name="hexdrum" vertex="{v}"/></asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="{FLOOR_FRICTION} 0.005 0.0001"/>
    <body name="B" pos="0 0 {APOTHEM}">
      {shape_xml(0.04, DRUM_FRICTION)}
    </body>
    <body name="A" pos="0 {2*HALF_LEN + 0.004} {APOTHEM + 0.0001}">
      <freejoint name="rootA"/>
      {shape_xml(MASS, DRUM_FRICTION)}
    </body>
  </worldbody>
</mujoco>
"""


def run_case(ex, yaw_deg, funnel, t_end=2.0, log=False):
    m = mujoco.MjModel.from_xml_string(build_xml())
    d = mujoco.MjData(m)
    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "A")
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "B")
    d.qpos[0] = ex
    h = math.radians(yaw_deg) / 2
    d.qpos[3:7] = [math.cos(h), 0, 0, math.sin(h)]       # rotation about z
    mujoco.mj_forward(m, d)
    s = MAGNET["pole"]
    next_log = 0.0

    while d.time < t_end:
        if log and d.time >= next_log:
            next_log += 0.1
            ra_ = d.xmat[a].reshape(3, 3)
            print(f"t={d.time:4.2f}  dx={(d.xpos[a][0]-d.xpos[b][0])*1000:7.2f} mm  dz={(d.xpos[a][2]-d.xpos[b][2])*1000:7.2f} mm  "
                  f"gap={(d.xpos[a][1]-d.xpos[b][1]-2*HALF_LEN)*1000:7.2f} mm  axis tilt={math.degrees(math.acos(max(-1, min(1, ra_[1, 1])))):5.1f} deg  "
                  f"yaw={math.degrees(math.atan2(ra_[1, 0], ra_[0, 0])):6.1f} deg  contacts={d.ncon}")
        xa, ra = d.xpos[a].copy(), d.xmat[a].reshape(3, 3)
        xb, rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3)
        F = np.zeros(3)
        T = np.zeros(3)
        for sx in (+s, -s):
            pa = xa + ra @ np.array([sx, -HALF_LEN, 0.0])    # A's -y face pole
            pb = xb + rb @ np.array([sx, +HALF_LEN, 0.0])    # B's +y face pole
            r = pb - pa
            dist = float(np.linalg.norm(r)) + 1e-9
            f = 0.5 * MAGNET["fmax"] / (1 + (dist / MAGNET["d0"]) ** 2) * r / math.sqrt(dist * dist + 0.0015 ** 2)   # smooth near contact: no direction flipping
            F += f
            T += np.cross(pa - xa, f)
        rc = (xb + rb @ np.array([0, HALF_LEN, 0.0])) - (xa + ra @ np.array([0, -HALF_LEN, 0.0]))
        gap = -rc[1]
        if gap > 0.0005:
            F += np.array([0.0, -PISTON, 0.0])
        if funnel and gap < FUNNEL["reach"]:
            fl = FUNNEL["kf"] * np.array([rc[0], 0.0, rc[2]])
            n = float(np.linalg.norm(fl))
            if n > FUNNEL["cap"]:
                fl *= FUNNEL["cap"] / n
            F += fl - FUNNEL["kd"] * np.array([d.qvel[0], 0.0, d.qvel[2]])
        d.xfrc_applied[a, :3] = F
        d.xfrc_applied[a, 3:] = T
        mujoco.mj_step(m, d)

    xa, ra = d.xpos[a], d.xmat[a].reshape(3, 3)
    xb = d.xpos[b]
    lat = math.hypot(xa[0] - xb[0], xa[2] - xb[2])
    yaw = abs(math.degrees(math.atan2(ra[1, 0], ra[0, 0])))
    gap = xa[1] - xb[1] - 2 * HALF_LEN
    return lat, yaw, gap


def main():
    if "--diag" in __import__("sys").argv:
        for ex_mm, funnel in ((0, False), (4, False), (4, True)):
            print(f"\n--- start offset {ex_mm} mm, yaw 0, funnel={funnel}")
            run_case(ex_mm / 1000, 0.0, funnel, log=True)
        return
    print(f"collision shape: {SHAPE_MODE}  (mesh = unreliable for face contact; use --stepped)")
    offsets = [0, 2, 4, 6, 8, 10]      # mm
    yaws = [0, 3, 6, 10]               # degrees
    rows = []
    for name, fun in (("plain two-pole magnets", False), ("magnets + funnel", True)):
        print(f"\n{name}   (rows: start yaw deg, cols: start offset mm; cell = final lateral mm / final yaw deg)")
        print("* = strict (<0.5 mm, <1 deg)   + = good (<1 mm, <2 deg)")
        print("yaw\\x  " + " ".join(f"{o:>9}" for o in offsets))
        strict = good = 0
        for yw in yaws:
            line = []
            for o in offsets:
                lat, yaw, gap = run_case(o / 1000, yw, fun)
                ok = lat < 0.0005 and yaw < 1.0 and abs(gap) < 0.001
                fine = lat < 0.001 and yaw < 2.0 and abs(gap) < 0.001
                strict += ok
                good += ok or fine
                line.append(f"{lat*1000:4.1f}/{yaw:3.1f}{'*' if ok else ('+' if fine else ' ')} ")
                rows.append([name, o, yw, f"{lat*1000:.2f}", f"{yaw:.2f}", f"{gap*1000:.2f}", ok, fine])
            print(f"{yw:>4}   " + " ".join(line))
        print(f"docked: {strict}/24 strict, {good}/24 good or better")
    with open("docking_results_v2.csv", "w", newline="") as f:
        csv.writer(f).writerows([["design", "offset_mm", "yaw_deg", "lat_err_mm", "yaw_err_deg", "gap_mm", "strict", "good"]] + rows)
    print("\nSaved docking_results_v2.csv")


if __name__ == "__main__":
    main()