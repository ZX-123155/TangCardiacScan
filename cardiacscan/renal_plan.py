"""长轴和横轴各以体模中心为参照，向有示教覆盖的一侧规划八线。"""
import argparse
from pathlib import Path

from loguru import logger
import numpy as np
from scipy.spatial.transform import Rotation

from .common import ROOT, setup, save, simulator
from .paths import fit_lanes, connect, angle_steps


def kidney_roi(xy, task, settings):
    """长轴沿世界 +X，横轴沿世界 -Y。末线经过已注册的肾脏中心。"""
    if task not in ('long','transverse'):
        raise ValueError('未知肾脏任务')
    w,h = settings['width_mm'],settings['sweep_mm']
    frame = np.eye(4)
    if task=='transverse':
        frame[:3,:3] = Rotation.from_euler('z',-90,degrees=True).as_matrix()
    frame[:3,3] = np.r_[xy,0.] - frame[:3,:3] @ [w/2,h,0.]
    return frame,w,h


def build_route(sim, cloud, task, cfg, outdir):
    roi = kidney_roi(sim.CENTER*1000,task,cfg['kidney'])
    view = np.r_[sim.CENTER*1000,850.]
    lanes,stats = fit_lanes(cloud,roi,view,cfg['path'])
    xyz,raw,cmd,ids = connect(lanes,cfg['path'])
    err = xyz[:,2]-1000*sim.surface(*(xyz[:,:2].T/1000))
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    if not np.all(np.isfinite(xyz)) or np.min(np.diff(arc))<=0:
        raise ValueError('非有限路径或重复点')
    with (outdir/(task+'.npz')).open('wb') as f:
        np.savez_compressed(f,xyz=xyz,raw=raw,cmd=cmd,lane=ids,arc=arc,task=task)
    info = dict(roi=roi,lanes=stats,length_mm=arc[-1],max_surface_error_mm=np.max(abs(err)),
                rms_surface_mm=np.sqrt(np.mean(err**2)),max_step_mm=np.max(np.diff(arc)),
                raw_step_deg=angle_steps(raw).max(),smoothed_step_deg=angle_steps(cmd).max())
    logger.info('{} 总长 {:.2f} mm，最大拟合 RMSE {:.3f}，体表最大偏差 {:.3f} mm，最大角步长 {:.3f}°',
                task,arc[-1],max(s['rmse_mm'] for s in stats),abs(err).max(),info['raw_step_deg'])
    return info


def plan(cfg,outdir,source='trusted'):
    from .cloud import reconstruct
    outdir.mkdir(parents=True,exist_ok=True)
    if source=='trusted':
        from .trusted.source import reference
        sim = reference(cfg)
    else:
        sim = simulator(cfg)
    rng = np.random.default_rng(cfg['seed'])
    cloud_cfg = dict(cfg['cloud'],**cfg['kidney']['cloud'])
    cloud,reg = reconstruct(sim,cloud_cfg,rng,cfg['seed'])
    summary = dict(source=source,registration=reg,seed=cfg['seed'],cloud=cloud_cfg,path=cfg['path'])
    for task in ('long','transverse'):
        summary[task] = build_route(sim,cloud,task,cfg,outdir)
    save(outdir/'geometry.json',summary)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path)
    cli.add_argument('--source',choices=['trusted','usforce'],default='trusted')
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    args = cli.parse_args()
    folder = ROOT/'results'/('trusted/plans' if args.source=='trusted' else 'renal')
    plan(setup(args.config),args.out or folder,args.source)
