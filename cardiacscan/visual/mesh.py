"""根据既有体模尺寸与关节网格生成渲染顶点，单位 m。"""
from dataclasses import dataclass
from functools import lru_cache
from ..common import ROOT

import numpy as np


@dataclass
class Shape:
    mesh: np.ndarray
    parent: str
    color: str
    kind: int = 0


def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


@lru_cache(maxsize=48)
def indices(rows,cols):
    start = np.arange(rows*cols).reshape(rows,cols)[:-1,:-1].ravel()
    return (start[:,None]+np.array([0,cols,1,1,cols,cols+1])).ravel()


def grid(p,n):
    data = np.concatenate([p,n],axis=-1).reshape(-1,6)
    return data[indices(*p.shape[:2])].astype('f')


def rounded(center,size,radius=.002):
    """圆边盒。六面采用相同的圆角投影。"""
    r = np.minimum(radius,np.min(size)*.47)
    half = np.asarray(size)/2
    panels = []
    for axis in range(3):
        i,j = (axis+1)%3,(axis+2)%3
        ranges = [np.r_[np.linspace(-h,-h+r,5),np.linspace(h-r,h,5)] for h in half]
        for sign in (1,-1):
            p = np.empty((10,10,3))
            p[:,:,axis] = sign*half[axis]
            p[:,:,i],p[:,:,j] = np.meshgrid(sign*ranges[i],ranges[j],indexing='ij')
            core = np.clip(p,-half+r,half-r)
            n = normalize(p-core)
            panels.append(grid(core+center+n*r,n))
    return np.vstack(panels)


def tube(radius,z0,z1,xy=(0,0),bevel=.0015):
    b = min(radius*.45,(z1-z0)*.42,bevel)
    ang = np.linspace(0,2*np.pi,65)
    x,y = np.cos(ang),np.sin(ang)
    t = np.linspace(0,np.pi/2,5)
    radii = np.r_[0,radius-b+b*np.sin(t),radius-b+b*np.cos(t),0]
    z = np.r_[z0,z0+b-b*np.cos(t),z1-b+b*np.sin(t),z1]
    n = np.r_[0,np.sin(t),np.cos(t),0]
    v = np.r_[-1,-np.cos(t),np.sin(t),1]
    pos = np.stack([np.outer(x,radii)+xy[0],np.outer(y,radii)+xy[1],np.tile(z,(len(x),1))],axis=2)
    normal = np.stack([np.outer(x,n),np.outer(y,n),np.tile(v,(len(x),1))],axis=2)
    return grid(pos,normal)


def robot_mesh(triangles):
    """合并相邻近共面顶点的法线，保留关节锐边。"""
    a,b,c = triangles.transpose(1,0,2)
    face = normalize(np.cross(b-a,c-a)).repeat(3,axis=0)
    pts = triangles.reshape(-1,3)
    _,idx = np.unique(pts.round(6),axis=0,return_inverse=True)
    all_normals = np.zeros((idx.max()+1,3))
    np.add.at(all_normals,idx,face)
    smooth = normalize(all_normals[idx])
    aligned = np.sum(face*smooth,axis=1)>.83
    return np.c_[pts,np.where(aligned[:,None],smooth,face)].astype('f')


def kidney(sim):
    u,v = np.meshgrid(np.linspace(-1,1,81),np.linspace(0,2*np.pi,73),indexing='ij')
    notch = .51*np.exp(-((u-.06)/.28)**2)
    r = np.sqrt(1-u*u)
    unit = np.stack([u,.5*notch+r*(1-.5*notch)*np.cos(v),r*np.sin(v)],-1)
    xyz = sim.ORGAN+unit*sim.RADII
    n = normalize(np.cross(np.gradient(xyz,axis=1),np.gradient(xyz,axis=0)))
    n[0,:,:] = [-1,0,0]
    n[-1,:,:] = [1,0,0]
    return grid(xyz,n)


def shell(sim):
    x,y = [np.linspace(c-w/2,c+w/2,k) for c,w,k in zip(sim.CENTER,sim.SIZE,(121,91))]
    x,y = np.meshgrid(x,y,indexing='ij')
    p = np.stack([x,y,sim.surface(x,y)],-1)
    n = normalize(np.cross(np.gradient(p,axis=0),np.gradient(p,axis=1)))
    sides = []
    for strip,outward in [(p[0],[ -1,0,0]),(p[-1],[1,0,0]),(p[:,0],[0,-1,0]),(p[:,-1],[0,1,0])]:
        foot = strip.copy()
        foot[:,2] = sim.CONFIG['block_base_m']
        slab = np.stack([foot,strip],axis=1)
        sides.append(grid(slab,np.broadcast_to(outward,slab.shape)))
    return grid(p,n),np.vstack(sides)


def tool(rig,native=None):
    h = rig.sensor['height_m']
    z = rig.mount[2,3]
    parts = [
        Shape(tube(.0385,0,h),'tool','E58032',3),
        Shape(tube(.0388,.001,.004),'tool','424E57'),
        Shape(tube(.0388,h-.004,h-.001),'tool','424E57')]
    parts.extend(native.parts(rig) if native else [
        Shape(tube(.019,h,h+.05),'tool','536C7E',3),
        Shape(tube(.014,h+.05,z-.008),'tool','183749',3),
        Shape(tube(.0148,z-.020,z-.017),'tool','60B7BB'),
        Shape(tube(.0145,z-.009,z),'tool','D6E6E7')])
    parts.extend([
        Shape(rounded([-.019,-.05,.042],[.055,.102,.010]),'tool','516375',3),
        Shape(rounded([-.038,-.094,.057],[.013,.018,.025]),'tool','516375',3),
        Shape(rounded([0,0,-.0125],[.090,.025,.025],.004),'camera','17928E',3),
        Shape(rounded([0,0,.0002],[.085,.020,.002]),'camera','0C2632')])
    for x in (-.034,.012,.034):
        parts.extend([Shape(tube(.005,.001,.0025,(x,0)),'camera','486171'),
                      Shape(tube(.0037,.0025,.003,(x,0)),'camera','0F1928')])
    return parts


def assembly(rig,sim,native=None):
    colors = ['526C80','348AC5','D3DEE7','B8CDD9','3694D2','BAD1DE','3792CD']
    if (ROOT/'local/ur5_visual').is_dir():
        from .ur5 import links
        parts = [Shape(mesh,name,rgb,3) for name,mesh,rgb in links(rig)]
    else:
        parts = [Shape(robot_mesh(rig.geometry[name]),name,rgb,3) for (name,_),rgb in zip(rig.links,colors,strict=True)]
    parts.extend(tool(rig,native))
    parts.append(Shape(rounded([.07,0,-.036],[15.,15.,.036],.015),'base','455A6B',1))
    parts.append(Shape(tube(.099,-.018,0.),'base','3E5363',3))
    parts.append(Shape(tube(.0993,-.012,-.009),'base','92BACA'))
    for phi in np.arange(6)*np.pi/3:
        pos = np.array([np.cos(phi),np.sin(phi)])*.086
        parts.append(Shape(tube(.0058,0,.003,pos),'base','252D34'))
    xy = sim.CENTER
    floor = sim.CONFIG['block_base_m']
    parts.extend([Shape(rounded([*xy,floor-.014],[.267,.207,.028],.006),'body','374E61',3),
                  Shape(rounded([*xy,floor-.007],[.268,.208,.002],.0006),'body','8CAAB8'),
                  Shape(rounded([*xy,floor-.001],[.241,.181,.0016]),'body','DDA77F')])
    if native:
        return parts+native.shapes()
    parts.append(Shape(kidney(sim),'body','A83931',4))
    top,sides = shell(sim)
    parts.extend([Shape(sides,'body','F7B77D',5),Shape(top,'body','FFCE98',6)])
    return parts
