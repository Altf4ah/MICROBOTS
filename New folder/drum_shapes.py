"""
Shared collision shape for the hex drum, so every test uses the same model.

Why this exists: MuJoCo mesh-on-mesh contact between flat faces is unreliable.
A perfectly aligned 8-drum stack collapsed with the mesh, but 14-drum stacks
stood with box geoms (drum_tower.py --scan --nogap --boxes). So drum-on-drum
tests should not use the mesh for contact.

Pick the shape with a command line flag on any script that imports this:
  (none)      original convex-hull mesh (unreliable for stacking and docking)
  --boxes     hexagon = 3 overlapping boxes, sharp corners, NO chamfer (end face too big)
  --stepped   boxes plus thin end plates, so the end face keeps the chamfered size
              (half-width across flats about 14.2 mm). Use this for design decisions.
"""
import math, sys
from drum_phase2 import R, HALF_LEN, CHAMFER, APOTHEM

MODE = "stepped" if "--stepped" in sys.argv else ("boxes" if "--boxes" in sys.argv else "mesh")


def _box(sx, sy, sz, py, ang):
    return (8 * sx * sy * sz, f'size="{sx:.6f} {sy:.6f} {sz:.6f}" pos="0 {py:.6f} 0" euler="0 {ang} 0"')


def shape_xml(mass, friction):
    fr = f'friction="{friction} 0.005 0.0001" condim="4"'
    if MODE == "mesh":
        return f'<geom type="mesh" mesh="hexdrum" mass="{mass}" {fr}/>'
    boxes = []
    if MODE == "boxes":
        for a in (0, 60, 120):
            boxes.append(_box(R, HALF_LEN, APOTHEM, 0.0, a))
    else:
        rr = R - CHAMFER * 1.2                 # end face circumradius, same as hex_vertices()
        ap = rr * math.sqrt(3) / 2
        core = HALF_LEN - CHAMFER              # full-size middle section
        for a in (0, 60, 120):
            boxes.append(_box(R, core, APOTHEM, 0.0, a))
            for sgn in (+1, -1):               # thin end plates, smaller hexagon
                boxes.append(_box(rr, CHAMFER / 2, ap, sgn * (HALF_LEN - CHAMFER / 2), a))
    total = sum(v for v, _ in boxes)
    return "".join(f'<geom type="box" {g} mass="{mass * v / total:.8f}" {fr}/>' for v, g in boxes)