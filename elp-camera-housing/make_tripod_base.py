import trimesh, numpy as np, sys
from trimesh.creation import cylinder, box
D=sys.argv[1]; out=sys.argv[2]; MODE=sys.argv[3] if len(sys.argv)>3 else 'nut'
INS_D=7.7; INS_L=10.0   # M6 x 10 long x 8 OD heat-set insert
stretch=None
# For the original 32 mm ELP boards (28 mm hole spacing). For 38 mm boards use elp38_housing.py.
HOLE_PITCH=28.0; G=(HOLE_PITCH-28.0)/2          # how far each side moves out
CUTS=((0,-11.3),(0,11.3),(1,-8.6),(1,11.2))      # planes that miss the lens opening, text and screw posts
def grow(m):
    for ax,c in CUTS:
        if G>0: m=stretch(m,ax,c,G)
    return m
base=grow(trimesh.load(D+'/elpr_mount_base.stl'))
ZF=-4.8                      # underside of the housing floor
keep=box(extents=[60,60,20]); keep.apply_translation([0,0,ZF+10])
body=trimesh.boolean.intersection([base,keep],engine='manifold')

H=12.5 if MODE=='nut' else 13.5; zb=ZF-H              # boss bottom
FLOOR=2.0; NUT_T=6.0; NUT_AF=11.5; HOLE=6.8; OVERRUN=3.0
# tapered boss d28 -> d31
boss=trimesh.creation.cone(radius=1,height=1)  # placeholder
def frustum(r0,r1,z0,z1,n=128):
    a=np.linspace(0,2*np.pi,n,endpoint=False)
    v=np.vstack([np.c_[r0*np.cos(a),r0*np.sin(a),np.full(n,z0)],np.c_[r1*np.cos(a),r1*np.sin(a),np.full(n,z1)]])
    return trimesh.convex.convex_hull(v)
boss=trimesh.boolean.union([frustum(13.0,14.0,zb,zb+1),frustum(14.0,15.5,zb+1,ZF+0.6)],engine='manifold')

if MODE=='nut':
    cuts=[]
    c=cylinder(radius=HOLE/2,height=FLOOR+NUT_T+OVERRUN+0.2,sections=64); c.apply_translation([0,0,zb-0.1+(FLOOR+NUT_T+OVERRUN+0.2)/2]); cuts.append(c)
    ch=frustum(HOLE/2+0.8,HOLE/2-0.01,zb-0.01,zb+0.8,64); cuts.append(ch)          # entry chamfer
    hexr=NUT_AF/2/np.cos(np.pi/6)
    hx=cylinder(radius=hexr,height=NUT_T,sections=6); hx.apply_translation([0,0,zb+FLOOR+NUT_T/2]); cuts.append(hx)
    sl=box(extents=[20,NUT_AF,NUT_T]); sl.apply_translation([-10,0,zb+FLOOR+NUT_T/2]); cuts.append(sl)   # side slot, -X
else:
    cuts=[]
    d=INS_L+0.5
    c=cylinder(radius=INS_D/2,height=d+0.1,sections=96); c.apply_translation([0,0,zb-0.1+(d+0.1)/2]); cuts.append(c)
    c=cylinder(radius=3.25,height=2.0,sections=64); c.apply_translation([0,0,zb+d-0.01+1.0]); cuts.append(c)   # screw overrun
    cuts.append(frustum(INS_D/2+0.5,INS_D/2-0.01,zb-0.01,zb+0.5,96))   # lead-in chamfer
# Wide cable opening: full width between the two screw posts, open at the rim (no edge across it)
WIDE='wide' in sys.argv[4:]
CW=2*(14.0+G-2.5-0.2); CY=-9.0-G; CZ=-3.0    # width, inner edge (y), bottom (z) in the original housing's coordinates
if WIDE:
    c=box(bounds=[[-CW/2,-40,CZ],[CW/2,CY,10]]); cuts.append(c)
    # matching lid: same gap through its skirt, down to the inside of its front face
    lid=trimesh.load(D+'/elpr_mount_lid.stl'); cx=lid.bounds[:,0].mean()
    lid.apply_translation([-cx,0,0]); lid=grow(lid)
    c=box(bounds=[[-CW/2,-40,-5.5],[CW/2,-18.5-G,5]])
    lid=trimesh.boolean.difference([lid,c],engine='manifold')
    print('lid',lid.bounds.round(2).tolist(),lid.is_watertight,len(lid.split()))
    lid.export(out.replace('base','lid').replace('_m6insert',''))
sec=base.section(plane_origin=[0,0,ZF+0.05],plane_normal=[0,0,1]).vertices[:,:2]
a=np.linspace(0,2*np.pi,128,endpoint=False); zt=ZF-5.0
tr=trimesh.convex.convex_hull(np.vstack([np.c_[sec,np.full(len(sec),ZF+0.6)],np.c_[14.9*np.cos(a),14.9*np.sin(a),np.full(128,zt)]]))
boss=trimesh.boolean.union([boss,tr],engine='manifold')
part=trimesh.boolean.union([body,boss],engine='manifold')
part=trimesh.boolean.difference([part]+cuts,engine='manifold')
part.apply_translation([0,0,-zb])   # sit flat on bed
print(part.bounds, part.is_watertight, part.volume)
part.export(out)
