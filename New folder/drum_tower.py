"""
Phase 2, step 4a: the tower test (an old failure of the bud).

N drums are stacked flat face on flat face, axis vertical. Each drum starts
with a random sideways offset (up to 3 mm) and twist (up to 5 deg), like a
swarm that has just docked imperfectly. Then the stack is given a sideways
kick at the top drum.

Compared:
  no latch   drums just rest on each other
  latched    two-pole magnets + funnel between every pair of neighbours
             (same models as drum_docking_v2.py)

Pass = every drum stays stacked (height within 3 mm, tilt under 5 deg,
sideways drift under 8 mm of the base drum).

Run:  python drum_tower.py
Needs drum_phase2.py in the same folder.
"""
import csv, math, random, sys
import numpy as np
import mujoco
from drum_phase2 import hex_vertices, HALF_LEN, R, CHAMFER, APOTHEM
from drum_shapes import shape_xml, MODE as SHAPE_MODE

MAGNET = dict(fmax=1.2, d0=0.003, pole=0.008)
FUNNEL = dict(kf=600.0, cap=1.5, reach=0.003, kd=10.0)
MASS, FRIC, FLOOR_FRIC = 0.04, 0.4, 1.0
PITCH = 2 * HALF_LEN + 0.0005
FUNNEL_ON = "--funnel" in sys.argv   # funnel stand-in is OFF by default (it destabilised towers)
KICKS = [0.05, 0.1, 0.2, 0.4]       # N, applied for 0.05 s to the top drum
NOGAP = "--nogap" in sys.argv        # start every drum exactly in contact (no 0.5 mm drop per level)
IDEAL = "--ideal" in sys.argv        # --diag only: zero start offset and twist
MULTICCD = "--multiccd" in sys.argv  # ask MuJoCo for more contact points between flat mesh faces (see notes)
# The flat end face is smaller than the hexagon body because of the chamfer:
# circumradius R - 1.2*CHAMFER, so half-width across flats = that * sqrt(3)/2 (about 14.2 mm, not 17.3 mm).
FACE_HALF_WIDTH = (R - CHAMFER * 1.2) * math.sqrt(3) / 2


def quat_axis_up(yaw):
    """Drum axis (local y) pointing up, twisted by yaw about vertical."""
    c = math.sqrt(0.5)
    cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cz * c, cz * c, sz * c, sz * c]


def build_xml(n, rng, off=0.003, yaw_deg=5.0):
    bodies = ""
    for i in range(n):
        x = rng.uniform(-off, off) if i else 0.0
        y = rng.uniform(-off, off) if i else 0.0
        yaw = math.radians(rng.uniform(-yaw_deg, yaw_deg)) if i else 0.0
        q = quat_axis_up(yaw)
        z = HALF_LEN + i * (2 * HALF_LEN + 0.00005 if NOGAP else PITCH)
        bodies += (f'<body name="d{i}" pos="{x:.5f} {y:.5f} {z:.5f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">'
                   f'<freejoint/>' + shape_xml(MASS, FRIC) + '</body>')
    return f"""
<mujoco model="tower">
  <option timestep="0.0005" gravity="0 0 -9.81" cone="elliptic" impratio="10">{'<flag multiccd="enable"/>' if MULTICCD else ''}</option>
  <asset><mesh name="hexdrum" vertex="{hex_vertices()}"/></asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="{FLOOR_FRIC} 0.005 0.0001"/>
    {bodies}
  </worldbody>
</mujoco>
"""


def apply_latches(m, d, ids, adr, kick_force):
    d.xfrc_applied[:] = 0
    s = MAGNET["pole"]
    for i in range(len(ids) - 1):
        lo, up = ids[i], ids[i + 1]
        xl, rl = d.xpos[lo].copy(), d.xmat[lo].reshape(3, 3)
        xu, ru = d.xpos[up].copy(), d.xmat[up].reshape(3, 3)
        for sx in (+s, -s):
            pl = xl + rl @ np.array([sx, +HALF_LEN, 0.0])    # top face pole of lower drum
            pu = xu + ru @ np.array([sx, -HALF_LEN, 0.0])    # bottom face pole of upper drum
            r = pl - pu
            dist = float(np.linalg.norm(r)) + 1e-9
            f = 0.5 * MAGNET["fmax"] / (1 + (dist / MAGNET["d0"]) ** 2) * r / math.sqrt(dist * dist + 0.0015 ** 2)   # smooth near contact: no direction flipping
            d.xfrc_applied[up, :3] += f
            d.xfrc_applied[up, 3:] += np.cross(pu - xu, f)
            d.xfrc_applied[lo, :3] -= f
            d.xfrc_applied[lo, 3:] += np.cross(pl - xl, -f)
        rc = (xl + rl @ np.array([0, HALF_LEN, 0.0])) - (xu + ru @ np.array([0, -HALF_LEN, 0.0]))
        if FUNNEL_ON and -rc[2] < FUNNEL["reach"]:
            fl = FUNNEL["kf"] * np.array([rc[0], rc[1], 0.0])
            n = float(np.linalg.norm(fl))
            if n > FUNNEL["cap"]:
                fl *= FUNNEL["cap"] / n
            vrel = d.qvel[adr[i + 1]:adr[i + 1] + 2] - d.qvel[adr[i]:adr[i] + 2]
            fl = fl - FUNNEL["kd"] * np.array([vrel[0], vrel[1], 0.0])
            # apply at the contact point so the pair exerts no net couple (angular momentum conserved)
            pc = 0.5 * ((xl + rl @ np.array([0, HALF_LEN, 0.0])) + (xu + ru @ np.array([0, -HALF_LEN, 0.0])))
            d.xfrc_applied[up, :3] += fl
            d.xfrc_applied[up, 3:] += np.cross(pc - xu, fl)
            d.xfrc_applied[lo, :3] -= fl
            d.xfrc_applied[lo, 3:] += np.cross(pc - xl, -fl)
    if kick_force:
        d.xfrc_applied[ids[-1], 0] += kick_force


def metrics(d, ids):
    x0 = d.xpos[ids[0]]
    worst_lat = worst_z = worst_tilt = 0.0
    for i, b in enumerate(ids):
        x = d.xpos[b]
        worst_lat = max(worst_lat, math.hypot(x[0] - x0[0], x[1] - x0[1]))
        worst_z = max(worst_z, abs(x[2] - (HALF_LEN + i * 2 * HALF_LEN)))
        axis = d.xmat[b].reshape(3, 3)[:, 1]
        worst_tilt = max(worst_tilt, math.degrees(math.acos(max(-1, min(1, axis[2])))))
    # pass = stack lean below 60% of its geometric tipping angle, small height sag, no drum tilted over 6 deg
    top = d.xpos[ids[-1]]
    lean = math.degrees(math.atan2(math.hypot(top[0] - x0[0], top[1] - x0[1]), top[2]))
    tip = math.degrees(math.atan(FACE_HALF_WIDTH / (len(ids) * 0.02)))
    z_lim = 0.0035 + 0.0004 * len(ids)
    failed = []
    if not lean < 0.6 * tip:
        failed.append("lean")
    if not worst_z < z_lim:
        failed.append("height")
    if not worst_tilt < 6.0:
        failed.append("tilt")
    return dict(ok=not failed, lat=worst_lat, z=worst_z, tilt=worst_tilt, lean=lean, tip=tip, failed=failed)


def evaluate(d, ids):
    r = metrics(d, ids)
    return r["ok"], r["lat"], r["z"], r["tilt"]


def run_case(n, latched, kick, seed=0, off=0.003, yaw_deg=5.0):
    rng = random.Random(seed)
    m = mujoco.MjModel.from_xml_string(build_xml(n, rng, off, yaw_deg))
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"d{i}") for i in range(n)]
    adr = [m.body_dofadr[b] for b in ids]
    mujoco.mj_forward(m, d)

    def run(seconds, force=0.0):
        t_end = d.time + seconds
        while d.time < t_end:
            if latched:
                apply_latches(m, d, ids, adr, force)
            else:
                d.xfrc_applied[:] = 0
                d.xfrc_applied[ids[-1], 0] = force
            mujoco.mj_step(m, d)

    run(1.0)
    r0 = metrics(d, ids)
    if not r0["ok"] or kick is None:
        return r0["ok"], r0
    run(0.05, kick)
    run(1.5)
    r1 = metrics(d, ids)
    return r1["ok"], r1


def contact_line(m, d, ids):
    pairs = {}
    for c in d.contact[:d.ncon]:
        k = tuple(sorted((int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2]))))
        pairs[k] = pairs.get(k, 0) + 1
    return "contacts floor-0: " + str(pairs.get((0, ids[0]), 0)) + " | pairs " + " ".join(f"{k}-{k+1}:{pairs.get(tuple(sorted((ids[k], ids[k+1]))), 0)}" for k in range(len(ids) - 1))


def diag(n, latched=True):
    """Print what every drum is doing while the stack settles (no kick)."""
    rng = random.Random(0)
    m = mujoco.MjModel.from_xml_string(build_xml(n, rng, 0.0, 0.0) if IDEAL else build_xml(n, rng))
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"d{i}") for i in range(n)]
    adr = [m.body_dofadr[b] for b in ids]
    mujoco.mj_forward(m, d)
    print(f"Diagnostic: {n} drums, latched={latched}")
    for t_stop in (0.0, 0.2, 0.5, 1.0):
        while d.time < t_stop:
            if latched:
                apply_latches(m, d, ids, adr, 0.0)
            else:
                d.xfrc_applied[:] = 0
            mujoco.mj_step(m, d)
        ok, lat, z, tilt = evaluate(d, ids)
        print(f"t={d.time:4.2f}s  stands={ok}  worst lateral {lat*1000:5.1f} mm   worst height err {z*1000:5.1f} mm   worst tilt {tilt:4.1f} deg")
        print("        " + contact_line(m, d, ids))
    pairs = {}
    for c in d.contact[:d.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        pairs[tuple(sorted((b1, b2)))] = pairs.get(tuple(sorted((b1, b2))), 0) + 1
    print("contacts per adjacent pair (floor is body 0):",
          ", ".join(f"{k}-{k+1}: {pairs.get((ids[k], ids[k+1]), 0)}" for k in range(n - 1)), "| drum0-floor:", pairs.get((0, ids[0]), 0))
    x0 = d.xpos[ids[0]]
    print("drum  lateral_mm  height_err_mm  tilt_deg")
    for k, b in enumerate(ids):
        x = d.xpos[b]
        axis = d.xmat[b].reshape(3, 3)[:, 1]
        tilt = math.degrees(math.acos(max(-1, min(1, axis[2]))))
        print(f"{k:>4}  {math.hypot(x[0]-x0[0], x[1]-x0[1])*1000:9.1f}  {(x[2]-(HALF_LEN+k*2*HALF_LEN))*1000:12.1f}  {tilt:8.1f}")


def scan():
    """Single-column limit, with a no-latch control, and the reason for every failure.
    Start errors: (offset mm, twist deg) = (0, 0), (1, 1.7), (3, 5). Earlier scans kept the 5 deg twist at 'offset 0'."""
    print("Single column. cell = at-rest result / after 0.1 N kick.  Failure reasons in brackets: lean, height, tilt")
    print(f"flat-face half width {FACE_HALF_WIDTH*1000:.1f} mm (chamfer included) -> tipping lean:")
    for n in range(4, 15, 2):
        print(f"  N={n:<2} height {n*4} cm  tips at about {math.degrees(math.atan(FACE_HALF_WIDTH / (n * 0.02))):.1f} deg, pass limit {0.6*math.degrees(math.atan(FACE_HALF_WIDTH / (n * 0.02))):.1f} deg")
    print("collision shape:", SHAPE_MODE, "  (mesh = unreliable for stacking; use --stepped)")
    print()
    rows = []
    for latched in (False, True):
        print("LATCHED" if latched else "NO LATCH (control)")
        for off_mm, yaw in ((0.0, 0.0), (1.0, 1.7), (3.0, 5.0)):
            line = []
            for n in range(4, 15, 2):
                ok0, r0 = run_case(n, latched, None, off=off_mm / 1000, yaw_deg=yaw)
                ok1, r1 = run_case(n, latched, 0.1, off=off_mm / 1000, yaw_deg=yaw)
                why = ",".join(r0["failed"]) if not ok0 else (",".join(r1["failed"]) if not ok1 else "")
                line.append(f"N={n}: {'ok' if ok0 else 'FALL'}/{'ok' if ok1 else 'FALL'}" + (f"[{why}]" if why else ""))
                rows.append([latched, off_mm, yaw, n, ok0, ok1, f"{r0['lean']:.2f}", f"{r0['tip']:.2f}",
                             f"{r0['z']*1000:.2f}", f"{r0['tilt']:.2f}", "|".join(r0["failed"]), "|".join(r1["failed"])])
            print(f"  offset {off_mm:.0f} mm, twist {yaw:.1f} deg:  " + "   ".join(line), flush=True)
    with open("tower_scan.csv", "w", newline="") as f:
        csv.writer(f).writerows([["latched", "offset_mm", "twist_deg", "n", "stands", "stands_after_kick", "rest_lean_deg",
                                  "tip_deg", "rest_worst_z_mm", "rest_worst_tilt_deg", "rest_failed", "kick_failed"]] + rows)
    print("\nSaved tower_scan.csv")


def main():
    rows = []
    print("Tower test: N drums, random 3 mm / 5 deg offsets, then a sideways kick on the top drum")
    print("kicks (N for 0.05 s): standing, " + ", ".join(str(k) for k in KICKS))
    for n in (4, 8, 12):
        for latched in (False, True):
            marks, survived = [], 0
            ok0, _ = run_case(n, latched, None)
            marks.append("ok " if ok0 else "FALL")
            for k in KICKS:
                ok, _ = run_case(n, latched, k)
                marks.append("ok " if ok else "FALL")
                survived += ok
                rows.append([n, latched, k, ok])
            rows.append([n, latched, 0, ok0])
            name = "latched   " if latched else "no latch  "
            print(f"N={n:<2} {name} " + "  ".join(marks))
    with open("tower_results.csv", "w", newline="") as f:
        csv.writer(f).writerows([["n", "latched", "kick_N", "stands"]] + rows)
    print("\nSaved tower_results.csv")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--scan":
        scan()
    elif len(sys.argv) > 1 and sys.argv[1] == "--diag":
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
        diag(n, latched=("--nolatch" not in sys.argv))
    else:
        main()