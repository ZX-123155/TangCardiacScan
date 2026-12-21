"""显示声束中心平面与形变后的八节点单元的交线。仅用于离屏照片。"""
from itertools import product

import numpy as np

from ..common import transform


def face_triangles(points):
    """以质心作扇形剖分。第四列从单元边界的 0 线性过渡到中心的 1。"""
    points = np.unique(points.round(11),axis=0)
    if len(points)<3:
        return []
    center = np.mean(points,axis=0)
    u,_,v = (points-center).T
    points = points[np.argsort(np.arctan2(v,u))]
    edge = np.column_stack((points,np.zeros(len(points))))
    interior = np.broadcast_to([*center,1.],edge.shape)
    return np.stack((interior,edge,np.roll(edge,-1,axis=0)),axis=1)


def cut_cells(nodes,pose):
    """将声窗坐标系的 y=0 平面切过材料网格，线性连接相邻棱上的交点。"""
    local = transform(np.linalg.inv(pose),nodes)
    local[...,1][abs(local[...,1])<1e-12] = 0.
    corners = np.array(list(product([0,1],repeat=3)))
    left,right = np.where(np.triu(np.sum(corners[:,None]!=corners[None,:],axis=2)==1))
    base = np.indices(np.array(local.shape[:3])-1).reshape(3,-1).T
    cells = local[tuple((base[:,None]+corners).transpose(2,0,1))]
    side = cells[:,:,1] >= 0.
    cut = side[:,left]!=side[:,right]
    faces = []
    for pts,mask in zip(cells,cut,strict=True):
        if not mask.any():
            continue
        a,b = pts[left[mask]],pts[right[mask]]
        p = a + (b-a)*(a[:,1:2]/(a[:,1:2]-b[:,1:2]))
        p[:,1] = 0.
        tri = face_triangles(p)
        if len(tri):
            faces.append(tri)
    if not faces:
        raise ValueError('当前成像平面没有切过任何材料单元')
    return np.concatenate(faces).reshape(-1,4).astype('f')
