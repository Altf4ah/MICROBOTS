"""
Phase 2, step 3: how sloppy can a docking approach be?

Two hex drums meet end to end (A slides toward a fixed B along the axis, y).
Each end face has a magnet: attraction F = Fmax / (1 + (d/d0)^2) between the
two face centres. A weak constant "piston" force pushes A toward B.

Two latch designs are compared:
  plain   magnets only
  funnel  magnets + funnel-and-bump: when the faces are within 2 mm a lateral
          centering force acts (a spring, capped), standing in for the cone
          geometry that physically guides the faces together.

Sweep: lateral offset (x) of A and yaw misalignment (rotation about z).
Pass = after 1.5 s the faces are within 0.5 mm laterally and 1 degree in yaw.

Run:  pip install mujoco numpy
      python drum_docking.py
Needs drum_phase2.py in the same folder (reuses the drum geometry).

Status: written without being able to run MuJoCo here. The magnet and funnel
numbers are placeholders; adjust MAGNET and FUNNEL to match a real part.
"""
import csv, math
import numpy as np
import mujoco
from drum_phase2 import hex_vertices, APOTHEM, HALF_LEN

MAGNET = dict(fmax=1.2, d0=0.003)          # N, m
FUNNEL = dict(kf=400.0, cap=1.0, reach=0.002)  # N/m, N, m
PISTON = 0.15                               # N
FRICTION = 1.0
MASS = 0.04


def build_xml():
    v = hex_vertices()
    return f"""
<mujoco model="dock">
  <option timestep="0.0005" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <asset><mesh name="hexdrum" vertex="{v}"/></asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="{FRICTION} 0.005 0.0001"/>
    <body name="B" pos="0 0 {APOTHEM}">
      <geom type="mesh" mesh="hexdrum" friction="{FRICTION} 0.005 0.0001" condim="4"/>
    </body>
    <body name="A" pos="0 {2*HALF_LEN + 0.004} {APOTHEM + 0.0001}">
      <freejoint name="rootA"/>
      <geom type="mesh" mesh="hexdrum" mass="{MASS}" friction="{FRICTION} 0.005 0.0001" condim="4"/>
    </body>
  </worldbody>
</mujoco>
"""


def run_case(ex, yaw_deg, funnel, t_end=1.5):
    m = mujoco.MjModel.from_xml_string(build_xml())
    d = mujoco.MjData(m)
    a = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "A")
    b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "B")
    d.qpos[0] = ex
    h = math.radians(yaw_deg) / 2
    d.qpos[3:7] = [math.cos(h), 0, 0, math.sin(h)]       # rotation about z
    mujoco.mj_forward(m, d)

    while d.time < t_end:
        xa, ra = d.xpos[a].copy(), d.xmat[a].reshape(3, 3)
        xb, rb = d.xpos[b].copy(), d.xmat[b].reshape(3, 3)
        pa = xa + ra @ np.array([0, -HALF_LEN, 0])        # A's -y face centre
        pb = xb + rb @ np.array([0, +HALF_LEN, 0])        # B's +y face centre
        r = pb - pa
        dist = float(np.linalg.norm(r)) + 1e-9
        f = MAGNET["fmax"] / (1 + (dist / MAGNET["d0"]) ** 2) * r / dist
        f = f + np.array([0, -PISTON, 0]) * (1.0 if dist > 0.0005 else 0.0)
        if funnel and abs(r[1]) < FUNNEL["reach"]:
            lat = np.array([r[0], 0.0, r[2]])
            fl = FUNNEL["kf"] * lat
            n = np.linalg.norm(fl)
            if n > FUNNEL["cap"]:
                fl *= FUNNEL["cap"] / n
            f = f + fl
        torque = np.cross(pa - xa, f)
        d.xfrc_applied[a, :3] = f
        d.xfrc_applied[a, 3:] = torque
        mujoco.mj_step(m, d)

    xa, ra = d.xpos[a], d.xmat[a].reshape(3, 3)
    xb = d.xpos[b]
    lat = math.hypot(xa[0] - xb[0], xa[2] - xb[2])
    yaw = math.degrees(math.atan2(ra[1, 0], ra[0, 0]))
    gap = xa[1] - xb[1] - 2 * HALF_LEN
    return lat, abs(yaw), gap


def main():
    offsets = [0, 2, 4, 6, 8, 10]      # mm
    yaws = [0, 3, 6, 10]               # degrees
    rows = []
    for name, fun in (("plain magnets", False), ("magnets + funnel", True)):
        print(f"\n{name}   (rows: start yaw deg, cols: start offset mm; cell = final lateral mm / final yaw deg, * = docked precisely)")
        print("yaw\\x  " + " ".join(f"{o:>9}" for o in offsets))
        for yw in yaws:
            line = []
            for o in offsets:
                lat, yaw, gap = run_case(o / 1000, yw, fun)
                ok = lat < 0.0005 and yaw < 1.0 and abs(gap) < 0.001
                line.append(f"{lat*1000:4.1f}/{yaw:3.1f}{'*' if ok else ' '} ")
                rows.append([name, o, yw, f"{lat*1000:.2f}", f"{yaw:.2f}", f"{gap*1000:.2f}", ok])
            print(f"{yw:>4}   " + " ".join(line))
    with open("docking_results.csv", "w", newline="") as f:
        csv.writer(f).writerows([["design", "offset_mm", "yaw_deg", "lat_err_mm", "yaw_err_deg", "gap_mm", "ok"]] + rows)
    print("\nSaved docking_results.csv")


if __name__ == "__main__":
    main()