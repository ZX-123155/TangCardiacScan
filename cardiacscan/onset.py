"""用路径真值复核仿体何时先超出死区，区分死区等待与进入补偿的时间。"""
import argparse
from pathlib import Path
import json

import numpy as np
from loguru import logger

from .common import ROOT, setup, save, simulator
from .evaluate import HZ, table


def path_xy(path,options,center):
    with np.load(path,allow_pickle=False) as a:
        start = np.flatnonzero(a['lane']==options['lanes'][0])[0]
        stop = np.flatnonzero(a['lane']==options['lanes'][1])[-1]+1
        if options['length']:
            stop = min(stop,np.searchsorted(a['arc'],a['arc'][start]+options['length'])+1)
        return a['xyz'][start:stop,:2]-center


def shifts(t,xy,ctrl):
    u = 2*np.pi*t/ctrl['motion_period_s']
    yaw = ctrl['motion_yaw_deg']*np.sin(u)
    a,b = np.cos(np.radians(yaw))-1,np.sin(np.radians(yaw))
    dx,dy,dz = np.asarray(ctrl['motion_mm'])[:,None]*np.sin([u,2*u,u])
    x,y = xy.T
    sx = dx[:,None]+np.outer(a,x)-np.outer(b,y)
    sy = dy[:,None]+np.outer(b,x)+np.outer(a,y)
    return np.sqrt(np.max(sx*sx+sy*sy,axis=1)+dz*dz),np.abs(yaw)


def onset(path,folder,center,limits):
    with (path/'summary.json').open(encoding='utf8') as f:
        report = json.load(f)
    opts,c = report['options'],report['config']
    if not opts['motion'] or opts['frozen']:
        raise ValueError('需要在线移动组')
    xy = path_xy(folder/Path(opts['route']).name,opts,center)
    s = table(path/'servo.csv')
    t0 = c['start_motion_s']
    duration = min(c['motion_period_s'],s['tick'][-1]/HZ-t0)
    t = np.arange(0,duration,1/HZ)
    displacement,rotation = shifts(t,xy,c)
    outside = (displacement>limits['translation_mm'])|(rotation>limits['rotation_deg'])
    first = float(t[outside][0]) if outside.any() else None
    on = (s['stage']==1)&(s['compensating']==1)
    observed = float(s['tick'][on][0]/HZ-t0) if on.any() else None
    diff = observed-first if first is not None and observed is not None else None
    return dict(max_path_shift_mm=displacement.max(),max_yaw_deg=rotation.max(),
                truth_threshold_s=first,compensating_s=observed,difference_s=diff)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('runs',type=Path,nargs='+')
    cli.add_argument('--plans',type=Path,default=ROOT/'results/renal')
    cli.add_argument('--limits',type=Path,default=ROOT/'results/renal/env_wsl.json')
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    cli.add_argument('--out',type=Path,default=ROOT/'results/renal/onset.json')
    args = cli.parse_args()
    center = simulator(setup(args.config)).CENTER*1000
    with args.limits.open(encoding='utf8') as f:
        limits = json.load(f)
    data = {p.name:onset(p,args.plans,center,limits) for p in args.runs}
    save(args.out,data)
    logger.info('运动阈值检查 {}',data)
