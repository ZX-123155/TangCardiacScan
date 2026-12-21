"""同一病例的真实分割网格、控制用双曲率声窗和三方向随动位移。"""
import numpy as np
from scipy.ndimage import map_coordinates

from ..trusted.source import directory,extension,sha
from .mesh import Shape,grid,normalize,robot_mesh


def probe_shapes(build_parts,height):
    parts = []
    for name,(points,faces,rgb) in build_parts(height).items():
        color = bytes(round(c*255) for c in rgb).hex()
        tri = points[faces]
        # 声窗中心为收束的圆环，只去掉零面积三角形。
        a,b,c = tri.transpose(1,0,2)
        keep = np.linalg.norm(np.cross(b-a,c-a),axis=1)>1e-14
        mesh = robot_mesh(tri[keep])
        parts.append(Shape(mesh,'acoustic',color,3 if name!='Window' else 0))
    return parts


def organ_mesh(path,center):
    with np.load(path,allow_pickle=False) as mesh:
        xyz = center + mesh['points_mm']*[.001,-.001,-.001]
        faces = mesh['faces']
    a,b,c = xyz[faces].transpose(1,0,2)
    n = np.zeros_like(xyz)
    normal = np.cross(b-a,c-a)
    for inds in faces.T:
        np.add.at(n,inds,normal)
    data = np.column_stack([xyz,normalize(n)])
    return data[faces.ravel()].astype('f')


def refined(strip,count=4):
    axis = [np.linspace(0,n-1,(n-1)*count+1) for n in strip.shape[:2]]
    uv = np.meshgrid(*axis,indexing='ij')
    return np.stack([map_coordinates(strip[...,d],uv,order=1,mode='nearest') for d in range(3)],axis=-1)


def boundary(nodes):
    top = refined(nodes[:,:,-1])
    normal = normalize(np.cross(np.gradient(top,axis=0),np.gradient(top,axis=1)))
    sides = []
    for v,n in [(nodes[0],[-1,0,0]),(nodes[-1],[1,0,0]),(nodes[:,0],[0,-1,0]),(nodes[:,-1],[0,1,0])]:
        panel = refined(v)
        sides.append(grid(panel,np.broadcast_to(n,panel.shape)))
    return grid(top,normal),np.vstack(sides)


class NativeModel:
    def __init__(self,cfg,info):
        base = directory(cfg)
        case = info['case']
        if case not in info['parameters']['cases']:
            raise ValueError('未知病例')
        file = base/'prepared'/case/'visual_mesh.npz'
        if sha(file)!=info['prepared']['visual_mesh.npz']:
            raise ValueError('重放的分割网格与采集时不匹配')
        for name in ('config.yaml','probe.py','full/grid.npy','warp.py','elastic.py'):
            if sha(base/name)!=info['extension'][name]:
                raise ValueError(f'重放环境有变动 {name}')
        self.beam = info['parameters']['probe']
        self.nodes = np.load(base/'full/grid.npy',allow_pickle=False)
        with extension(cfg) as api:
            self.warp = api.warp.Warp(self.nodes)
            self.build_parts = api.probe.build_parts
        i,j = np.array(self.nodes.shape[:2])//2
        self.organ = organ_mesh(file,self.nodes[i,j,-1])

    def parts(self,rig):
        return probe_shapes(self.build_parts,rig.mount[2,3]-rig.sensor['height_m'])

    def shapes(self):
        top,sides = boundary(self.nodes)
        w = self.beam['width_mm']*.0005
        h = self.beam['depth_mm']*.001
        panel = np.array([[[-w,0,0],[-w,0,h]],[[w,0,0],[w,0,h]]])
        quad = grid(panel,np.broadcast_to([0.,-1.,0.],panel.shape))
        return [Shape(self.organ,'body','AD3932',4),Shape(sides,'body','F7B77D',5),
                Shape(top,'body','FFCE98',6),Shape(quad,'acoustic','FFFFFF',7)]

    def uvw(self,vertices):
        coords,h = self.warp.locate(vertices)
        if h.min() < -1e-5 or h.max() > 1.00001:
            raise ValueError('显示网格超过 FEM 有效层')
        return ((coords.T+.5)/self.nodes.shape[:3]).astype('f')


def volume_bytes(field):
    return np.ascontiguousarray(field.transpose(2,1,0,3),dtype='f').tobytes()
