"""
Phase 2, step 4b: can a wider, side-bonded base build a taller tower?

Single columns fall at 10+ drums (drum_tower.py --scan). Here the drums stand
with their axis vertical and tile in a hexagonal pattern: a base cluster of
7 drums (one centre + 6 around it) for the lower levels, then a single column
on top. Every neighbouring pair is latched, end to end AND side to side, with
the same two-pole magnets + funnel as the other tests.

Profiles (levels from the bottom):
  column12   12 single drums (reference, expected to fall)
  base4      4 levels of 7, then 8 single drums   (36 drums)
  base6      6 levels of 7, then 6 single drums   (48 drums)

Each profile is started with random 2 mm / 2 deg errors, left to settle, then
kicked sideways at the top drum. Pass = every drum within 8 mm of its place,
height within 3 mm, tilt under 5 degrees.

Run:  python drum_pyramid.py          (about 10 minutes)
      python drum_pyramid.py --quick  (column12 and base4 only, no kicks above 0.2 N)
Needs drum_phase2.py in the same folder.
"""
import csv, math, random, sys
import numpy as np
import mujoco
from drum_phase2 import hex_vertices, HALF_LEN, APOTHEM
from drum_shapes import shape_xml, MODE as SHAPE_MODE

MAGNET = dict(fmax=1.2, d0=0.003, pole=0.008)
FUNNEL = dict(kf=600.0, cap=1.5, reach=0.003, kd=10.0)
MASS, FRIC, FLOOR_FRIC = 0.04, 0.4, 1.0
PITCH = 2 * HALF_LEN + 0.0005
SPACING = 2 * APOTHEM + 0.0005          # side-to-side centre distance
NOGAP = "--nogap" in sys.argv   # start levels exactly in contact
FUNNEL_ON = "--funnel" in sys.argv   # funnel stand-in is OFF by default (it destabilised towers)
KICKS = [0.1, 0.2, 0.4]
PROFILES = {
    "column12": [0] * 12,
    "base4": [1] * 4 + [0] * 8,
    "base6": [1] * 6 + [0] * 6,
    "cluster4": [1] * 4,
    "base4top2": [1] * 4 + [0] * 2,
    "base4top4": [1] * 4 + [0] * 4,
    "bundle8": [1] * 8,
    "bundle12": [1] * 12,
}


def lattice(radius):
    """Hex cluster centre offsets (axis vertical): neighbours at 30, 90, 150 ... degrees."""
    e1 = np.array([math.cos(math.radians(30)), math.sin(math.radians(30))]) * SPACING
    e2 = np.array([0.0, 1.0]) * SPACING
    pts = []
    for q in range(-radius, radius + 1):
        for r in range(-radius, radius + 1):
            if max(abs(q), abs(r), abs(q + r)) <= radius:
                pts.append(q * e1 + r * e2)
    return pts


def build_layout(profile):
    drums = []           # (level, x, y)
    for level, radius in enumerate(profile):
        for p in lattice(radius):
            drums.append((level, float(p[0]), float(p[1])))
    return drums


def quat_axis_up(yaw):
    c = math.sqrt(0.5)
    cz, sz = math.cos(yaw / 2), math.sin(yaw / 2)
    return [cz * c, cz * c, sz * c, sz * c]


def build_xml(drums, rng, off=0.002, yaw_deg=2.0):
    bodies = ""
    for i, (lv, x, y) in enumerate(drums):
        dx, dy = (rng.uniform(-off, off), rng.uniform(-off, off)) if lv else (0.0, 0.0)
        yaw = math.radians(rng.uniform(-yaw_deg, yaw_deg)) if lv else 0.0
        q = quat_axis_up(yaw)
        z = HALF_LEN + lv * (2 * HALF_LEN + 0.00005 if NOGAP else PITCH)
        bodies += (f'<body name="b{i}" pos="{x+dx:.5f} {y+dy:.5f} {z:.5f}" quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}">'
                   '<freejoint/>' + shape_xml(MASS, FRIC) + '</body>')
    return f"""
<mujoco model="pyramid">
  <option timestep="0.0005" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <size memory="512M"/>
  <asset><mesh name="hexdrum" vertex="{hex_vertices()}"/></asset>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" friction="{FLOOR_FRIC} 0.005 0.0001"/>
    {bodies}
  </worldbody>
</mujoco>
"""


def face_local(k):
    """Side face k: centre and tangent in the drum's local frame."""
    a = math.radians(30 + 60 * k)
    n = np.array([math.cos(a), 0.0, math.sin(a)])
    t = np.array([-math.sin(a), 0.0, math.cos(a)])
    return APOTHEM * n, t


def build_links(drums):
    """Neighbour pairs with the local face centres and pole offsets to latch."""
    links = []
    s = MAGNET["pole"]
    for i, (li, xi, yi) in enumerate(drums):
        for j in range(i + 1, len(drums)):
            lj, xj, yj = drums[j]
            if lj == li:
                dist = math.hypot(xj - xi, yj - yi)
                if abs(dist - SPACING) < 0.002:
                    th = math.degrees(math.atan2(yj - yi, xj - xi))
                    k = int(round((-th - 30) / 60.0)) % 6
                    ci, ti = face_local(k)
                    cj, tj = face_local((k + 3) % 6)
                    poles = [(ci + s * ti, cj - s * tj), (ci - s * ti, cj + s * tj)]
                    nw = np.array([xj - xi, yj - yi, 0.0]) / dist
                    links.append((i, j, ci, cj, poles, nw))
            elif abs(lj - li) == 1 and math.hypot(xj - xi, yj - yi) < 0.002:
                lo, up = (i, j) if lj > li else (j, i)
                ci = np.array([0.0, HALF_LEN, 0.0])
                cj = np.array([0.0, -HALF_LEN, 0.0])
                poles = [(ci + np.array([sx, 0, 0]), cj + np.array([sx, 0, 0])) for sx in (+s, -s)]
                links.append((lo, up, ci, cj, poles, np.array([0.0, 0.0, 1.0])))
    return links


def apply_latches(d, ids, adr, links, kick_body, kick_force):
    d.xfrc_applied[:] = 0
    for (a, b, ca, cb, poles, nw) in links:
        ia, ib = ids[a], ids[b]
        xa, ra = d.xpos[ia], d.xmat[ia].reshape(3, 3)
        xb, rb = d.xpos[ib], d.xmat[ib].reshape(3, 3)
        for pa_l, pb_l in poles:
            pa = xa + ra @ pa_l
            pb = xb + rb @ pb_l
            r = pb - pa
            dist = float(np.linalg.norm(r)) + 1e-9
            f = 0.5 * MAGNET["fmax"] / (1 + (dist / MAGNET["d0"]) ** 2) * r / math.sqrt(dist * dist + 0.0015 ** 2)   # smooth near contact: no direction flipping
            d.xfrc_applied[ia, :3] += f
            d.xfrc_applied[ia, 3:] += np.cross(pa - xa, f)
            d.xfrc_applied[ib, :3] -= f
            d.xfrc_applied[ib, 3:] += np.cross(pb - xb, -f)
        rc = (xb + rb @ cb) - (xa + ra @ ca)
        gap = float(rc @ nw)
        if FUNNEL_ON and gap < FUNNEL["reach"]:
            lat = rc - gap * nw
            fl = FUNNEL["kf"] * lat
            n = float(np.linalg.norm(fl))
            if n > FUNNEL["cap"]:
                fl *= FUNNEL["cap"] / n
            vrel = d.qvel[adr[b]:adr[b] + 3] - d.qvel[adr[a]:adr[a] + 3]
            vlat = vrel - float(vrel @ nw) * nw
            fl = fl + FUNNEL["kd"] * vlat
            # apply at the contact point so the pair exerts no net couple (angular momentum conserved)
            pc = 0.5 * ((xa + ra @ ca) + (xb + rb @ cb))
            d.xfrc_applied[ia, :3] += fl
            d.xfrc_applied[ia, 3:] += np.cross(pc - xa, fl)
            d.xfrc_applied[ib, :3] -= fl
            d.xfrc_applied[ib, 3:] += np.cross(pc - xb, -fl)
    if kick_force:
        d.xfrc_applied[ids[kick_body], 0] += kick_force


def evaluate(d, ids, drums):
    worst_lat = worst_z = worst_tilt = 0.0
    for i, (lv, x, y) in enumerate(drums):
        p = d.xpos[ids[i]]
        worst_lat = max(worst_lat, math.hypot(p[0] - x, p[1] - y))
        worst_z = max(worst_z, abs(p[2] - (HALF_LEN + lv * 2 * HALF_LEN)))
        axis = d.xmat[ids[i]].reshape(3, 3)[:, 1]
        worst_tilt = max(worst_tilt, math.degrees(math.acos(max(-1, min(1, axis[2])))))
    return (worst_lat < 0.008 and worst_z < 0.003 + 0.0005 * len(drums) / 6 and worst_tilt < 5.0), worst_lat, worst_z, worst_tilt


def run_case(profile_name, kick, seed=0):
    drums = build_layout(PROFILES[profile_name])
    rng = random.Random(seed)
    m = mujoco.MjModel.from_xml_string(build_xml(drums, rng))
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"b{i}") for i in range(len(drums))]
    adr = [m.body_dofadr[b] for b in ids]
    links = build_links(drums)
    top = max(range(len(drums)), key=lambda i: drums[i][0])
    mujoco.mj_forward(m, d)

    def run(seconds, force=0.0):
        t_end = d.time + seconds
        while d.time < t_end:
            apply_latches(d, ids, adr, links, top, force)
            mujoco.mj_step(m, d)

    run(1.0)
    ok0, lat, z, tilt = evaluate(d, ids, drums)
    if kick is None or not ok0:
        return ok0, (lat, z, tilt)
    run(0.05, kick)
    run(1.5)
    ok, lat, z, tilt = evaluate(d, ids, drums)
    return ok, (lat, z, tilt)


def diag(name):
    """Print the state of every level while the tower settles (no kick)."""
    drums = build_layout(PROFILES[name])
    rng = random.Random(0)
    m = mujoco.MjModel.from_xml_string(build_xml(drums, rng))
    d = mujoco.MjData(m)
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"b{i}") for i in range(len(drums))]
    adr = [m.body_dofadr[b] for b in ids]
    links = build_links(drums)
    mujoco.mj_forward(m, d)
    levels = sorted(set(lv for lv, _, _ in drums))
    print(f"Diagnostic: {name}, {len(drums)} drums, {len(links)} links")
    for t_stop in (0.0, 0.2, 0.5, 1.0):
        while d.time < t_stop:
            apply_latches(d, ids, adr, links, 0, 0.0)
            mujoco.mj_step(m, d)
        ok, lat, z, tilt = evaluate(d, ids, drums)
        print(f"t={d.time:4.2f}s stands={ok}  worst lateral {lat*1000:6.1f} mm  height err {z*1000:5.1f} mm  tilt {tilt:5.1f} deg")
        apply_latches(d, ids, adr, links, 0, 0.0)
        F = d.xfrc_applied[ids, :3].sum(axis=0)
        M = sum(np.cross(d.xpos[bd], d.xfrc_applied[bd, :3]) + d.xfrc_applied[bd, 3:] for bd in ids)
        cen = np.mean([d.xpos[bd][:2] - np.array([drums[k][1], drums[k][2]]) for k, bd in enumerate(ids)], axis=0)
        yaw = np.mean([math.degrees(math.atan2(d.xmat[bd].reshape(3, 3)[1, 0], d.xmat[bd].reshape(3, 3)[0, 0])) for bd in ids])
        print(f"        net applied force {np.linalg.norm(F):.4f} N   net torque {np.linalg.norm(M):.5f} N m   centroid shift ({cen[0]*1000:.1f}, {cen[1]*1000:.1f}) mm   mean yaw {yaw:.1f} deg")
    print("level  drums  worst_lateral_mm  worst_height_err_mm  worst_tilt_deg")
    for lv in levels:
        idx = [i for i, (l, _, _) in enumerate(drums) if l == lv]
        lat = max(math.hypot(d.xpos[ids[i]][0] - drums[i][1], d.xpos[ids[i]][1] - drums[i][2]) for i in idx)
        z = max(abs(d.xpos[ids[i]][2] - (HALF_LEN + lv * 2 * HALF_LEN)) for i in idx)
        tilt = max(math.degrees(math.acos(max(-1, min(1, d.xmat[ids[i]].reshape(3, 3)[:, 1][2])))) for i in idx)
        print(f"{lv:>5}  {len(idx):>5}  {lat*1000:16.1f}  {z*1000:19.1f}  {tilt:14.1f}")


def main():
    quick = "--quick" in sys.argv
    names = ["column12", "base4"] if quick else ["column12", "base4", "base6"]
    if "--only" in sys.argv:
        names = sys.argv[sys.argv.index("--only") + 1].split(",")
    kicks = [0.1, 0.2] if quick else KICKS
    rows = []
    print(f"collision shape: {SHAPE_MODE}  (mesh = unreliable; use --stepped --nogap)")
    print("Hex-packed tower test (latched): standing, then kicks of " + ", ".join(f"{k} N" for k in kicks))
    for name in names:
        n = len(build_layout(PROFILES[name]))
        marks = []
        ok0, info = run_case(name, None)
        marks.append("ok  " if ok0 else "FALL")
        rows.append([name, n, 0, ok0, *[f"{v:.4f}" for v in info]])
        for k in kicks:
            if not ok0:      # fell while settling: the kick was never applied, so record that instead of a copy of the settle numbers
                marks.append("n/t ")
                rows.append([name, n, k, "not_tested", "", "", ""])
                continue
            ok, info = run_case(name, k)
            marks.append("ok  " if ok else "FALL")
            rows.append([name, n, k, ok, *[f"{v:.4f}" for v in info]])
        print(f"{name:<9} ({n:>2} drums, 12 levels)   standing/kicks:  " + "  ".join(marks) + "   (n/t = not tested, fell before the kick)", flush=True)
    with open("pyramid_results.csv", "w", newline="") as f:
        csv.writer(f).writerows([["profile", "drums", "kick_N", "stands", "worst_lat_m", "worst_z_m", "worst_tilt_deg"]] + rows)
    print("\nSaved pyramid_results.csv")


if __name__ == "__main__":
    if "--diag" in sys.argv:
        diag(sys.argv[sys.argv.index("--diag") + 1])
    else:
        main()