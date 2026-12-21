"""检查每幅已保存三维位移场的单元内部，而不只检查高斯点。"""
import argparse
from pathlib import Path

from loguru import logger
import numpy as np

from ..common import load,save,setup
from .accel import determinants
from .hd import blocks
from .source import extension,sha


def coefficients(vertices,cells,grads):
    # 三线性六面体的行列式对每个局部坐标最高二次。
    # 将 -1,0,1 的逐轴采样转换成 Bernstein 基系数，利用凸包性质。
    raw = determinants(vertices,cells,grads).reshape(3,3,3,-1)
    for axis in range(3):
        view = np.moveaxis(raw,axis,0)
        view[1] = 2*view[1]-.5*(view[0]+view[2])
    return raw


class CellAudit:
    def __init__(self,cfg):
        with extension(cfg) as api:
            self.grid = np.load('full/grid.npy',allow_pickle=False)
            self.grid_sha = sha('full/grid.npy')
            self.reference = api.bounds.Bounds(self.grid)
            self.threshold = api.common.cfg['fem']['min_jacobian']
        self.grads = np.array(self.reference.gradients)
        self.base = coefficients(self.grid,self.reference.conn,self.grads)
        np.testing.assert_allclose(self.base,self.reference.base,rtol=1e-12,atol=0)
        if self.base.min()<=0.:
            raise ValueError('参考单元无正行列式保证')
        self.checked = 0

    def limits(self,u,verify=False):
        if u.shape!=self.grid.shape or not np.isfinite(u).all() or np.any(u[:,:,0]!=0.):
            raise ValueError('位移形状、有限性或基底边界错误')
        if not u.any():
            return 1.,1.
        d = coefficients(self.grid+u,self.reference.conn,self.grads)/self.base
        lo,hi = float(d.min()),float(d.max())
        if not self.threshold<lo<=hi<np.inf:
            raise ValueError(f'存在无法排除畸变的有限元单元 {lo} / {hi}')
        if verify:
            np.testing.assert_allclose([lo,hi],self.reference.limits(u),atol=1e-10,rtol=0)
            self.checked += 1
        return lo,hi


def inspect(cfg,folder,timeout):
    audit = CellAudit(cfg)
    rows = []
    for block_id,(block,_) in enumerate(blocks(folder,timeout)):
        for k,u,active in zip(block['index'],block['u_m'],block['fem_force_n'],strict=True):
            if k!=len(rows)+1 or (active>0 and not np.any(u)):
                raise ValueError('包序跳变或承载时位移为空')
            rows.append(audit.limits(u,verify=(k==block['index'][0])))
        if block_id%20==0:
            logger.info('{} 已检查 {} 个三维场',folder.name,len(rows))
    meta = load(folder/'summary.json')
    if meta['trusted']['extension']['full/grid.npy']!=audit.grid_sha or len(rows)!=meta['capture_frames']:
        raise ValueError('材料网格或图像数量不匹配')
    array = np.asarray(rows)
    out = dict(frames=len(rows),elements=len(audit.reference.conn),hz=meta['config']['image_hz'],
               sampled_against_original=audit.checked,grid_sha=audit.grid_sha,lower=float(array[:,0].min()),
               upper=float(array[:,1].max()),minimum_index=int(np.argmin(array[:,0])+1))
    with (folder/'det_bounds.npy').open('wb') as f:
        np.save(f,array,allow_pickle=False)
    save(folder/'field_check.json',out)
    logger.info('全体积单元检查完成 {}',out)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('runs',type=Path,nargs='+')
    cli.add_argument('--timeout',type=float,default=0.,help='允许等待后续数据块的最长秒数')
    args = cli.parse_args()
    cfg = setup()
    for run in args.runs:
        inspect(cfg,run,args.timeout)
