"""Flat plate with the "Into a new world" drawing raised on top.
Print orientation: plate flat on the bed, drawing up. No supports.
Run: uv run --with opencv-python-headless --with numpy --with scikit-image --with shapely --with trimesh --with manifold3d --with mapbox-earcut --with scipy --with networkx python new_world_plate.py
"""
import cv2, numpy as np, trimesh
from pathlib import Path
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize, remove_small_objects, remove_small_holes

DRAW_W = 120.0    # mm, width of the drawing (height follows)
MARGIN = 4.0      # mm, plate border around the drawing
CORNER_R = 4.0    # mm, plate corner radius
PLATE_T = 2.0     # mm, plate thickness
RAISE = 1.0       # mm, height of the raised lines
MIN_LINE = 0.9   # mm, thinnest line allowed (two 0.45 mm extrusions)
GAP = 0.65        # 0..1, higher separates close pencil lines more
LOW, HIGH = 5, 10 # pencil detection: faint lines kept if joined to strong ones
UP = 3            # upscaling for smooth outlines
HERE = Path(__file__).parent

# --- trace the green pencil
im = cv2.imread(str(HERE / "drawing.jpg")).astype(np.float32)
g = im[..., 1] - (im[..., 0] + im[..., 2]) / 2
paper = cv2.medianBlur(np.clip(g + 128, 0, 255).astype(np.uint8), 101).astype(np.float32) - 128
g = g - paper
near = cv2.GaussianBlur(g, (0, 0), 7)                # local average: opens gaps between close lines
g = cv2.GaussianBlur(g, (0, 0), 1.1)
g = np.minimum(g, (g - GAP * near) * 1.6)
g = cv2.resize(g, None, fx=UP, fy=UP, interpolation=cv2.INTER_CUBIC)
m = apply_hysteresis_threshold(g, LOW, HIGH)
m = remove_small_objects(m, 60 * UP * UP)
m = remove_small_holes(m, 12 * UP * UP)
xs = np.where(m.any(0))[0]; ys = np.where(m.any(1))[0]
mm = DRAW_W / (xs[-1] - xs[0])                       # mm per pixel
k = int(round(MIN_LINE / mm)) | 1
fat = cv2.dilate(skeletonize(m).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
m = ((m | (fat > 0)) * 255).astype(np.uint8)
m = cv2.GaussianBlur(cv2.copyMakeBorder(m, 9, 9, 9, 9, cv2.BORDER_CONSTANT), (0, 0), 2.5)
m = (m > 127).astype(np.uint8)

# --- outlines to polygons (y flipped so it reads correctly from above)
cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
pt = lambda c: np.c_[c[:, 0, 0], -c[:, 0, 1]] * mm
polys = []
for i, c in enumerate(cs):
    if hier[0][i][3] != -1 or len(c) < 4: continue
    holes, j = [], hier[0][i][2]
    while j != -1:
        if len(cs[j]) >= 4: holes.append(pt(cs[j]))
        j = hier[0][j][0]
    polys.append(Polygon(pt(c), holes).buffer(0))
art = unary_union(polys).simplify(0.03).buffer(0)
x0, y0, x1, y1 = art.bounds
r = CORNER_R
plate = box(x0 - MARGIN + r, y0 - MARGIN + r, x1 + MARGIN - r, y1 + MARGIN - r).buffer(r, quad_segs=16)

# --- solids
parts = [trimesh.creation.extrude_polygon(plate, PLATE_T)]
for p in getattr(art, "geoms", [art]):
    if p.area < 0.5: continue
    s = trimesh.creation.extrude_polygon(p, RAISE + 0.5); s.apply_translation((0, 0, PLATE_T - 0.5))
    parts.append(s)
body = trimesh.boolean.union(parts, engine="manifold")
body.apply_translation(-body.bounds[0])

# --- checks
ex = body.extents
assert body.is_watertight and body.is_volume
assert body.body_count == 1, body.body_count
assert abs(ex[2] - PLATE_T - RAISE) < 1e-3 and ex[0] < 240 and ex[1] < 210
down = body.face_normals[:, 2] < -0.01
assert body.triangles_center[down][:, 2].max() < 0.01, "overhang found"
assert plate.contains(art)
thin = art.difference(art.buffer(-0.4).buffer(0.42)).area / art.area
body.export(HERE / "new_world_plate.stl")
print("size mm", ex.round(2), "volume cm3", round(body.volume / 1000, 1), "faces", len(body.faces), "raised pieces", len(parts) - 1, "share under 0.8 mm: %.1f%%" % (100 * thin))

# --- preview rendered from the finished mesh: height map with simple shading
S = 10
W, H = int(ex[0] * S), int(ex[1] * S)
sec = body.section(plane_origin=(0, 0, PLATE_T + RAISE / 2), plane_normal=(0, 0, 1))
img = np.full((H, W, 3), 255, np.uint8)
def draw(z, col):
    loops = [np.round(np.c_[l[:, 0] * S, H - l[:, 1] * S]).astype(np.int32) for l in body.section(plane_origin=(0, 0, z), plane_normal=(0, 0, 1)).discrete]
    cv2.fillPoly(img, loops, col)
draw(PLATE_T / 2, (225, 225, 225)); draw(PLATE_T + RAISE / 2, (60, 150, 60))
cv2.imwrite(str(HERE / "new_world_plate_preview.png"), img)
