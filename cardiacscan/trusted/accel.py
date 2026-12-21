"""局部数值加速可选。直接使用原始网格、单元连接和积分梯度。"""
import ctypes as c
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

from loguru import logger
import numpy as np

from ..common import ROOT
from .source import sha

SRC = Path(__file__).with_name('warp_kernel.cpp')
SUFFIX = '.dll' if os.name=='nt' else '.so'
BIN = ROOT/'local'/('warp_'+sha(SRC)[:16]+SUFFIX)


def build():
    BIN.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=BIN.parent) as tmp:
        path = Path(tmp)/BIN.name
        extra = ['-static-libgcc','-static-libstdc++'] if os.name=='nt' else ['-fPIC']
        subprocess.run(['g++','-O3','-std=c++17','-ffp-contract=off','-shared',*extra,
                        str(SRC),'-o',str(path)],check=True)
        path.replace(BIN)
    logger.info('编译完成 {}',BIN.name)


@lru_cache(maxsize=1)
def kernel():
    lib = c.CDLL(str(BIN))
    dbl = np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    idx = np.ctypeslib.ndpointer(dtype='int64',flags='C_CONTIGUOUS')
    byt = np.ctypeslib.ndpointer(dtype='uint8',flags='C_CONTIGUOUS')
    lib.inverse_grid.argtypes = [c.c_int]*3+[dbl,c.c_double,dbl,dbl,c.c_int,dbl,c.c_int,dbl,byt]
    lib.inverse_grid.restype = c.c_double
    lib.hex_determinants.argtypes = [c.c_int,c.c_int,dbl,idx,dbl,dbl]
    lib.hex_determinants.restype = None
    return lib


def determinants(vertices,conn,gradients):
    if vertices.ndim!=4 or vertices.shape[-1]!=3 or conn.ndim!=2 or conn.shape[1]!=8:
        raise ValueError('六面体维度错误')
    if gradients.shape[1:]!=(8,3) or conn.min()<0 or conn.max()>=vertices.size//3:
        raise ValueError('无效单元连接或梯度')
    result = np.empty((len(gradients),len(conn)))
    kernel().hex_determinants(len(conn),len(gradients),np.ascontiguousarray(vertices),
                              np.ascontiguousarray(conn,np.int64),np.ascontiguousarray(gradients),result)
    return result


def accelerated(api):
    params = api.warp.F

    class FastWarp(api.warp.Warp):
        def __init__(self,grid):
            super().__init__(grid)
            self.axes = np.r_[self.x,self.y,self.h]
            self.top = np.ascontiguousarray(grid[:,:,-1,2])
            self.shape = (len(self.x),len(self.y),len(self.h))
            if grid.shape!=(*self.shape,3) or min(self.shape)<2:
                raise ValueError('位移网格与材料坐标轴不一致')

        def det(self,d):
            return determinants(d,self.conn,self.G)

        def inverse(self,xyz):
            if self.u.shape!=self.grid.shape or xyz.ndim!=2 or xyz.shape[1]!=3:
                raise ValueError('反解输入形状错误')
            if not np.isfinite(xyz).all() or not np.isfinite(self.u).all():
                raise ValueError('非有限坐标')
            target = np.ascontiguousarray(xyz,'float64')
            valid = np.empty(len(xyz),'uint8')
            q = target.copy()
            error = kernel().inverse_grid(*self.shape,self.axes,self.base,self.top,np.ascontiguousarray(self.u),
                                          len(q),target,params['inverse_iterations'],q,valid)
            if not np.isfinite(error) or error>params['max_inverse_error_mm']:
                raise ValueError(f'反变换残差 {error} mm')
            return q,valid.astype(bool),error

    return FastWarp


if __name__=='__main__':
    build()
    kernel()
