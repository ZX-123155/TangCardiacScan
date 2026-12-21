"""在同一反馈位姿上对照未经改动的 Renal3D89 与本工程适配器。"""
import argparse
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter

import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation

from ..common import ROOT,save,setup,load
from .mechanics import MovingFEM
from .imaging import NativeEcho
from .source import ACOUSTIC,extension


def validate(cfg,case,poses,fast=True):
    body = MovingFEM(cfg,False,fast=fast)
    echo = NativeEcho(cfg,body,'long',case)
    ref = body.surface.tissue
    rig = SimpleNamespace(sim=cfg['lmr']/'experiments/phantom_benchmark/simulation')
    settings = dict(load(cfg['renal']/'config.yaml'),physics_hz=cfg['control']['force_hz'])
    with extension(cfg) as api:
        original = api.tissue3d.Phantom(rig,settings,solver=api.calibrated.ValidContact())
        expected = api.volume.Native(case)
    state = []
    for p in poses:
        state.append(compare_pose(body,echo,ref,original,expected,p))
    metrics = np.array(state)
    names = 'force_n moment_nm sensor_wrench displacement_m jacobian inverse_mm gray valid seg'.split()
    diff = dict(zip(names,metrics[:,:len(names)].max(0),strict=True))
    if max(diff.values())>1e-9:
        raise ValueError(f'与基准不等价 {diff}')
    return dict(poses=len(state),case=case,fast=fast,max_abs_error=diff,
                original_ms=np.median(metrics[:,-1]),adapted_ms=np.median(metrics[:,-2]))


def compare_pose(body,echo,ref,original,expected,p):
    def err(x,y):
        return float(np.max(np.abs(np.asarray(x,dtype=float)-np.asarray(y,dtype=float))))
    probe = p @ ACOUSTIC.T
    probe[:3,3] += body.shift
    flange = probe.copy()
    flange[:3,3] -= .285*probe[:3,2]
    start = perf_counter()
    f = body.reaction(probe,0.,ref.dt)
    sensor = body.measure(flange,probe[:3,3],f)
    echo.scan(probe[:3,3]*1000,probe[:3,:3],True)
    converted = echo.volume.slice(ref,echo.pose)
    split = perf_counter()
    fp,_,mp = original.response(p)
    u = original.solver.displacement(original.solution)
    original.warp.set_field(u)
    baseline = expected.slice(original,p)
    _,_,sri = original.sensor.sample(flange,probe[:3,3],fp)
    sri[3:] += original.sensor.rotation@flange[:3,:3].T@mp
    end = perf_counter()
    return (err(fp,f),err(mp,body.moment),err(sensor,sri),err(original.warp.u,ref.warp.u),
            err([ref.warp.min_j,ref.warp.max_j],[original.warp.min_j,original.warp.max_j]),
            err(converted['inverse_mm'],baseline['inverse_mm']),
            *(err(converted[k],baseline[k]) for k in ('image','valid','seg')),
            (split-start)*1000,(end-split)*1000)


def samples(cfg,n):
    from .source import reference
    rest = reference(cfg)
    rng = np.random.default_rng(cfg['seed'])
    for j in range(n):
        p = np.eye(4)
        x,y = rest.CENTER+rng.uniform(-.016,.016,size=2)
        angles = np.r_[rng.uniform(-5,5,2),90*(j%2)]
        p[:3,:3] = np.diag([1.,-1.,-1.])@Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
        p[:3,3] = [x,y,float(rest.surface(x,y))-rng.uniform(.002,.010)]
        yield p


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--count',type=int,default=24)
    cli.add_argument('--out',type=Path,default=ROOT/'results/trusted/equivalence.json')
    args = cli.parse_args()
    cfg = setup()
    report = validate(cfg,cfg['trusted']['case'],samples(cfg,args.count))
    save(args.out,report)
    logger.info('同位姿验证 {}',report)
