"""离线用固定压入和预设采样点测量数据支持范围，不使用标签或伺服表现。"""
from pathlib import Path
import argparse
from loguru import logger
import numpy as np

from ..common import ROOT, save, setup
from ..isc import Window
from .mechanics import MovingFEM
from .imaging import NativeEcho


def poses(path,protocol):
    with np.load(path,allow_pickle=False) as plan:
        for line in protocol['lanes']:
            ids = np.flatnonzero(plan['lane']==line)
            for f in protocol['fractions']:
                i = ids[round(f*(len(ids)-1))]
                p = np.eye(4)
                p[:3,:3] = plan['cmd'][i]
                p[:3,3] = (plan['xyz'][i]+protocol['depth_mm']*p[:3,2])*.001
                yield line,f,p


def measure(cfg,case,plans):
    body = MovingFEM(cfg,False)
    echo = NativeEcho(cfg,body,'long',case)
    protocol = cfg['trusted']['calibration']
    grid = echo.volume.grids[echo.size][0]
    windows = [Window(dict(echo.window.cfg,angle_deg=a),grid[...,0],grid[...,2]+echo.p['origin_mm'])
               for a in protocol['widths_deg']]
    rows = []
    for task in ('long','transverse'):
        for line,f,pose in poses(plans/(task+'.npz'),protocol):
            pose[:3,3] += body.shift
            body.reaction(pose,0.,1/cfg['control']['force_hz'])
            body.surface.observe()
            raw = echo.volume.slice(echo.tissue,body.local(pose,0.))
            for w in windows:
                valid = raw['valid'][w.mask]
                count = np.bincount(w.indices[valid],minlength=len(w.count))
                usable = (valid.mean()>=w.cfg['minimum_coverage'] and
                          min(count/w.count)>=cfg['kidney']['sector_coverage'])
                rows.append(dict(task=task,line=line,fraction=f,width=w.cfg['angle_deg'],
                                 mean=valid.mean(),worst=min(count/w.count),usable=bool(usable)))
    rates = {}
    for width in protocol['widths_deg']:
        rates[width] = [float(np.mean([r['usable'] for r in rows if r['width']==width and r['task']==k]))
                        for k in ('long','transverse')]
    accepted = [w for w,pair in rates.items() if min(pair)>=protocol['usable_fraction']]
    return dict(case=case,calibration=protocol,rates=rates,recommended=max(accepted,default=None),samples=rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--plans',type=Path,default=ROOT/'results/trusted/plans')
    cli.add_argument('--out',type=Path,default=ROOT/'results/trusted/aperture.json')
    args = cli.parse_args()
    cfg = setup()
    report = measure(cfg,cfg['trusted']['case'],args.plans)
    save(args.out,report)
    logger.info('按长轴、横轴顺序，各角度满足支持度的比例 {}，选用 {}°',report['rates'],report['recommended'])
