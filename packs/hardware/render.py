"""Renders of CAD solids so the designer (human or agent) can look at the result.

Solids are exported to STL and drawn by MuJoCo's renderer, which sorts depth
correctly. Sizes are in mm.
"""
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from build123d import export_stl
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw


def render(items: list, path: Path, title: str = "", views=((22, -60), (22, 120), (88, -90)), size=(760, 640)):
    """items: [(solid, colour, alpha)]. One panel per (elevation, azimuth), as seen from that direction."""
    tmp = Path(tempfile.mkdtemp())
    assets, geoms, lo, hi = "", "", np.full(3, np.inf), np.full(3, -np.inf)
    for i, (solid, colour, alpha) in enumerate(items):
        export_stl(solid, str(tmp / f"m{i}.stl"), tolerance=0.02, angular_tolerance=0.15)
        bb = solid.bounding_box()
        lo = np.minimum(lo, [bb.min.X, bb.min.Y, bb.min.Z]); hi = np.maximum(hi, [bb.max.X, bb.max.Y, bb.max.Z])
        r, g, b = to_rgb(colour)
        assets += f'<mesh name="m{i}" file="{tmp / f"m{i}.stl"}" scale="0.001 0.001 0.001"/>'
        geoms += f'<geom type="mesh" mesh="m{i}" rgba="{r:.3f} {g:.3f} {b:.3f} {alpha}" contype="0" conaffinity="0"/>'
    lo, hi = lo / 1000, hi / 1000
    centre, span = (lo + hi) / 2, float(np.linalg.norm(hi - lo))
    xml = f"""<mujoco><compiler balanceinertia="true"/>
  <visual><global offwidth="{size[0]}" offheight="{size[1]}"/><quality shadowsize="4096"/>
    <headlight ambient="0.5 0.5 0.5" diffuse="0.5 0.5 0.5" specular="0.05 0.05 0.05"/><map znear="0.01"/></visual>
  <asset><texture type="skybox" builtin="gradient" rgb1="0.97 0.97 0.96" rgb2="0.86 0.87 0.88" width="64" height="384"/>{assets}</asset>
  <worldbody><light pos="{centre[0] + span} {centre[1] - span} {hi[2] + 2 * span}" dir="-0.4 0.4 -0.8" diffuse="0.45 0.45 0.45"/>
    <geom type="plane" size="{span * 3} {span * 3} 0.01" pos="{centre[0]} {centre[1]} {lo[2] - 0.0005}" rgba="0.74 0.75 0.76 1"/>
    {geoms}</worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = centre
    cam.distance = span * 1.35
    shots = []
    with mujoco.Renderer(model, size[1], size[0]) as r:
        for el, az in views:
            cam.azimuth, cam.elevation = az + 180, -el
            r.update_scene(data, camera=cam)
            shots.append(r.render().copy())
    img = Image.fromarray(np.hstack(shots))
    if title:
        band = Image.new("RGB", (img.width, 34), "white")
        ImageDraw.Draw(band).text((12, 10), title, fill=(30, 30, 30))
        out = Image.new("RGB", (img.width, img.height + 34), "white")
        out.paste(band, (0, 0)); out.paste(img, (0, 34))
        img = out
    img.save(path)
    return path
