"""只读导入 Renal3D89 的脚本式模块，隔离同名模块与相对路径。"""
from contextlib import chdir, contextmanager
from importlib import import_module
from pathlib import Path
import sys
from types import SimpleNamespace
import hashlib

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..common import ROOT, load

MODULES = ('common','elastic','contact','bounds','calibrated','warp','tissue3d','volume','probe')
# LMR +Y 沿声窗长边，Renal3D89 +X 沿声窗长边，两者 +Z 均指向组织。
ACOUSTIC = np.array([[0.,-1.,0.,0.],[1.,0.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]])


def directory(cfg):
    return (ROOT/cfg['trusted']['root']).resolve(strict=True)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@contextmanager
def extension(cfg):
    """仅用于单进程启动阶段，构造以后恢复工作目录和导入表。"""
    base = directory(cfg)
    paths,bytecode = list(sys.path),sys.dont_write_bytecode
    old = {key:sys.modules.pop(key) for key in MODULES if key in sys.modules}
    try:
        sys.path.insert(0,str(base))
        sys.dont_write_bytecode = True
        with chdir(base):
            mod = {key:import_module(key) for key in MODULES}
            if any(Path(m.__file__).resolve()!=base/(k+'.py') for k,m in mod.items()):
                raise ImportError('Renal3D89 模块路径不匹配')
            yield SimpleNamespace(**mod)
    finally:
        sys.path[:] = paths
        sys.dont_write_bytecode = bytecode
        for key in MODULES:
            sys.modules.pop(key,None)
        sys.modules.update(old)


class Rest:
    """双视点和跟随点云共用未加载的六面体顶面。"""
    def __init__(self,grid):
        self.grid = grid
        self.top = grid[:,:,-1]
        i,j = np.array(self.top.shape[:2])//2
        self.CENTER = self.top[i,j,:2].copy()
        self.axes = self.top[:,0,0],self.top[0,:,1]
        self.height = RegularGridInterpolator(self.axes,self.top[...,2])

    def surface(self,x,y):
        return self.height((x,y))

    def coords(self,xy):
        return np.column_stack([np.interp(xy[:,i],axis,np.arange(len(axis))) for i,axis in enumerate(self.axes)])


def reference(cfg):
    return Rest(np.load(directory(cfg)/'full/grid.npy',allow_pickle=False))


def provenance(cfg,case):
    base = directory(cfg)
    meta = load(base/'prepared'/case/'geometry.json')
    parts = [m+'.py' for m in MODULES]+['config.yaml','fem/calibration.json']
    parts += ['full/'+p for p in ('setup.json','valid_fit.json','grid.npy','compliance.npy','response.npy','patch.npy')]
    files = {p:sha(base/p) for p in parts}
    if files['full/response.npy']!=load(base/'full/setup.json')['basis_sha']:
        raise ValueError('三维响应基摘要与 full/setup.json 不一致')
    prepared = base/'prepared'/case
    data = {p:sha(prepared/p) for p in ('geometry.json','native.npy','mask.npy','visual_mesh.npz')}
    if data['visual_mesh.npz']!=load(prepared/'surface_check.json')['sha256']:
        raise ValueError('病例网格摘要错误')
    return dict(case=case,source='IRCAD TRUSTED',original=meta['source'],prepared=data,
                extension=files,parameters=load(base/'config.yaml'),acoustic_from_lmr=ACOUSTIC.T)
