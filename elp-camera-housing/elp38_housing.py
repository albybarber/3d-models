# Clamp-style housing for a 38 x 38 mm ELP camera board (e.g. the 1080p global-shutter module).
# The board is NOT screwed: it sits in a pocket in the base and the lid clamps its edges.
# Four M3 screws go through the case corners, outside the board.
# Mounts with a heat-set insert in the foot (default M6 x 10 long x 8 OD).
#
#   python3 elp38_housing.py            -> elp38_base.stl, elp38_lid.stl, elp38_spacer.stl
#
# Coordinates: z up = towards the lens. Base sits on its foot (z<0), lid sits on the base top.
import numpy as np, trimesh, os
from shapely.geometry import box as sbox, Point
from shapely.ops import unary_union

# ---------------- parameters (mm) ----------------
BOARD      = 38.0    # board width (square)
BOARD_T    = 1.6     # board thickness
FIT        = 0.6     # total clearance around the board in its pocket
LEDGE      = 2.0     # width of the shelf the board edge rests on
BACK_SPACE = 14.0    # room behind the board for the connector, its plug and the cable bend
FLOOR      = 3.0     # back plate thickness
CLAMP      = 0.1     # lid presses this much into the board, so it is held firmly
BOARD_TO_TOP = 5.0   # from the front face of the board up to the top edge of the base
SPACER     = False   # True: also export a frame that fills the gap between lid ridge and board
LID_RIDGE  = 2.0     # height of the ridge under the lid (a separate spacer frame fills the rest of the gap)
RIDGE_FIT  = 0.2     # clearance per side between the lid ridge and the pocket wall

SCREW_POS  = 21.8    # M3 screw centres at (+-SCREW_POS, +-SCREW_POS): just outside the board corners
OUTER      = 54.0    # outside width of the case
CORNER_R   = 3.0
M3_PILOT   = 2.6     # base: M3 screw threads straight into this hole
M3_DEPTH   = 12.0
M3_CLEAR   = 3.4     # lid: clearance hole
M3_HEAD_D  = 6.0     # lid: counterbore for the screw head
M3_HEAD_H  = 3.0

LID_T      = 4.5     # lid plate thickness
LID_RELIEF = 1.5     # lid underside is hollowed this deep inside the clamping border
LENS_OFFSET = 0.0    # grow (+) or shrink (-) the lens opening all round, mm
# The lens opening is copied exactly from the original lid (elpr_mount_lid.stl, same folder):
# 16.5 mm square body, 24.5 mm across the ears, small notch on the side opposite the cable.
def original_lens_outline():
    from shapely.geometry import Polygon
    here = os.path.dirname(os.path.abspath(__file__))
    l = trimesh.load(os.path.join(here, 'elpr_mount_lid.stl')); l.apply_translation([-l.bounds[:, 0].mean(), 0, 0])
    for e in l.section(plane_origin=[0, 0, -7], plane_normal=[0, 0, 1]).discrete:
        P = Polygon(e[:, :2])
        if P.area < 400 and P.contains(Point(0, 0)):
            return Polygon(np.c_[-e[:, 0], e[:, 1]]).simplify(0.01)   # mirrored: as seen from the front
    raise RuntimeError('lens opening not found in elpr_mount_lid.stl')

CABLE_SIDE = True    # open the -y side wall fully, between the corner screw blocks (no edge)

FOOT       = 40.0    # flat foot (rounded square) that sits on the camera mount
FOOT_STRAIGHT = 3.5
CHAMFER    = (OUTER - FOOT) / 2   # 45 degree taper from case to foot: prints without supports
INS_D, INS_L = 7.7, 10.0          # heat-set insert hole (M6 x 10 x 8 OD)
OVERRUN    = 1.5                  # extra depth for a screw longer than the insert

# ---------------- helpers ----------------
def rrect(w, h, r):
    return sbox(-w/2 + r, -h/2 + r, w/2 - r, h/2 - r).buffer(r, resolution=16)
def prism(poly, z0, z1):
    m = trimesh.creation.extrude_polygon(poly, z1 - z0); m.apply_translation([0, 0, z0]); return m
def cyl(r, z0, z1, x=0, y=0, n=64):
    return prism(Point(x, y).buffer(r, resolution=n // 4), z0, z1)
def hull(*meshes):
    return trimesh.convex.convex_hull(np.vstack([m.vertices for m in meshes]))
U = lambda ms: trimesh.boolean.union(ms, engine='manifold')
S = lambda a, bs: trimesh.boolean.difference([a] + bs, engine='manifold')
CORNERS = [(sx * SCREW_POS, sy * SCREW_POS) for sx in (-1, 1) for sy in (-1, 1)]

POCKET   = BOARD + FIT
CAV      = POCKET - 2 * LEDGE
Z_SHELF  = FLOOR + BACK_SPACE                 # board back face
Z_BOARD  = Z_SHELF + BOARD_T                  # board front face
Z_TOP    = Z_BOARD + BOARD_TO_TOP             # base top / lid underside
Z_RIDGE  = Z_TOP - LID_RIDGE                  # bottom of the lid ridge
SPACER_H = Z_RIDGE - Z_BOARD + CLAMP          # frame between lid ridge and board
Z_FOOT   = -(CHAMFER + FOOT_STRAIGHT)         # bed

# ---------------- base ----------------
def make_base():
    outer = rrect(OUTER, OUTER, CORNER_R)
    body = prism(outer, 0, Z_TOP)
    foot = U([hull(prism(outer, -0.01, 0.0), prism(rrect(FOOT, FOOT, 4), -CHAMFER, -CHAMFER + 0.01)),
              prism(rrect(FOOT, FOOT, 4), Z_FOOT, -CHAMFER + 0.01)])
    part = U([body, foot])
    cuts = [prism(rrect(POCKET, POCKET, 0.8), Z_SHELF, Z_TOP + 1),        # board pocket
            prism(rrect(CAV, CAV, 2.0), FLOOR, Z_SHELF + 0.01)]          # space behind board
    for x, y in CORNERS:
        cuts.append(cyl(M3_PILOT / 2, Z_TOP - M3_DEPTH, Z_TOP + 1, x, y, 32))
    if CABLE_SIDE:   # whole side open from the floor to the top, between the corner screw blocks
        w = CAV
        cuts.append(prism(sbox(-w / 2, -OUTER, w / 2, -CAV / 2 + 0.01), FLOOR, Z_TOP + 1))
    # insert from the bottom of the foot, closed above so the screw can't reach the board
    cuts += [cyl(INS_D / 2, Z_FOOT - 1, Z_FOOT + INS_L + 0.5, n=96),
             cyl(3.25, Z_FOOT + INS_L + 0.4, Z_FOOT + INS_L + 0.5 + OVERRUN),
             hull(cyl(INS_D / 2 + 0.5, Z_FOOT - 0.01, Z_FOOT, n=96), cyl(INS_D / 2 - 0.01, Z_FOOT + 0.5, Z_FOOT + 0.51, n=96))]
    assert Z_FOOT + INS_L + 0.5 + OVERRUN < FLOOR - 1.0, "insert hole would break into the camera cavity"
    return S(part, cuts)

# ---------------- lid ----------------
def make_lid():
    z0, z1 = Z_TOP, Z_TOP + LID_T
    part = prism(rrect(OUTER, OUTER, CORNER_R), z0, z1)
    if LID_RIDGE > 0:   # ridge that drops into the pocket and presses on the board's edge
        part = U([part, prism(rrect(POCKET - 2 * RIDGE_FIT, POCKET - 2 * RIDGE_FIT, 0.8), Z_RIDGE, z0 + 0.01)])
    lens = original_lens_outline()
    if LENS_OFFSET: lens = lens.buffer(LENS_OFFSET, resolution=8)
    cuts = [prism(lens, Z_RIDGE - 1, z1 + 1),
            prism(rrect(BOARD - 2 * LEDGE, BOARD - 2 * LEDGE, 2.0), Z_RIDGE - 1, z0 + LID_RELIEF)]  # clear parts on the board's front
    for x, y in CORNERS:
        cuts += [cyl(M3_CLEAR / 2, z0 - 1, z1 + 1, x, y, 32), cyl(M3_HEAD_D / 2, z1 - M3_HEAD_H, z1 + 1, x, y, 48)]
    return S(part, cuts)

# ---------------- spacer frame: drops in on top of the board so the lid still holds it ----------------
def make_spacer():
    o, i = POCKET - 2 * RIDGE_FIT, BOARD - 2 * LEDGE
    return S(prism(rrect(o, o, 0.8), Z_BOARD - CLAMP, Z_RIDGE), [prism(rrect(i, i, 2.0), Z_BOARD - 2, Z_RIDGE + 1)])

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    base, lid, spacer = make_base(), make_lid(), make_spacer()
    print('board pocket %.1f mm, behind-board space %.1f mm, cable opening %.1f mm wide x %.1f mm tall'
          % (POCKET, BACK_SPACE, CAV, Z_TOP - FLOOR))
    print('M3 screw length: %.1f mm through lid + up to %.1f mm into base  ->  M3 x 10 or M3 x 12'
          % (LID_T - M3_HEAD_H, M3_DEPTH))
    # print orientation: base on its foot, lid on its front face
    base.apply_translation([0, 0, -Z_FOOT])
    lid.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0])); lid.apply_translation([0, 0, -lid.bounds[0, 2]])
    spacer.apply_translation([0, 0, -spacer.bounds[0, 2]])
    for n, m in (('elp38_base.stl', base), ('elp38_lid.stl', lid)) + ((('elp38_spacer.stl', spacer),) if SPACER else ()):
        print(n, np.round(m.bounds, 2).tolist(), 'watertight', m.is_watertight, 'bodies', len(m.split()))
        m.export(os.path.join(here, n))
