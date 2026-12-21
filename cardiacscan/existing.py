"""既有 USForce 数据和真实融合点云的独立检查。"""
import argparse
from pathlib import Path
import numpy as np
from loguru import logger

from .common import ROOT, setup, load, save, transform
from .isc import Window
from .paths import fit_lanes


def renal(cfg):
    from renal_sim.volumes import tracked_pixels, compound
    from renal_sim.io import digest, config
    from renal_sim.imaging import Volume
    rc = config()
    root = cfg['renal']/'data'
    source = root/'USForce'
    manifest = load(source/'index.json')
    sweep = rc['sweep']
    x,z = np.meshgrid(np.arange(224)-sweep['apex_px'][0], np.arange(224)-sweep['apex_px'][1])
    near,far = np.array(cfg['audit']['usforce_mm'])/sweep['pitch_mm']+sweep['near_px']
    w = Window(dict(cfg['isc'],angle_deg=2*sweep['half_angle_deg'],radial_mm=[near,far]),x,z)
    fan,_ = tracked_pixels(rc)
    assert np.all(fan[w.mask])
    results = []
    for ep in manifest['episodes']:
        check = ep['split']=='train' and ep['episode'] in (3,11)
        if not check and ep['split']!='val':
            continue
        p = source/Path(ep['file']).name
        if digest(p)!=ep['sha256']:
            raise ValueError('USForce 哈希异常')
        r = np.load(p,mmap_mode='r',allow_pickle=False)
        if check:
            vol = Volume(root/(ep['task']+'.npz'),rc,ep['task'])
            a,s,v,n = compound(r,ep['task'],rc)
            np.testing.assert_array_equal(a,vol.data)
            np.testing.assert_array_equal(s,vol.support)
            np.testing.assert_allclose(v,vol.voxel)
        obs = [w.read(frame['us']) for frame in r if frame['stage']]
        phi = [abs(o.phi) for o in obs if o.phi is not None]
        results.append(dict(episode=ep['episode'],task=ep['task'],split=ep['split'],contact=len(obs),
                            activated=len(phi),gray=np.mean([o.gray for o in obs]),
                            abs_phi=np.mean(phi) if phi else None,reconstructed=check))
    return dict(revision=manifest['revision'],episodes=results)


def real_cloud(cfg):
    root = cfg['lmr']/'Tang2024_repro_20261111/data'
    with np.load(root/'fused_v2.npz',allow_pickle=False) as f:
        p = f['points'].astype(float)*1000
    a,b = np.array(cfg['audit']['real_box_mm']).reshape(2,3)
    pc = p[((p>=a)&(p<=b)).all(1)]
    frame = np.eye(4)
    frame[:3,3] = a
    roi = (frame,*(b-a)[:2])
    out = []
    for width in cfg['audit']['widths_mm']:
        local = dict(cfg['path'],slice_mm=width)
        try:
            _,stats = fit_lanes(pc,roi,(a+b)/2+[0,0,600],local)
            out.append(dict(width=width,stats=stats))
        except ValueError as err:
            out.append(dict(width=width,failure=str(err)))
    return dict(total=len(p),selected=len(pc),box=[a,b],by_width=out)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=ROOT/'results/renal')
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    cli.add_argument('--check-historical-cloud',action='store_true')
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    cfg = setup(args.config)
    if args.check_historical_cloud:
        real = real_cloud(cfg)
        save(args.out/'real_cloud.json',real)
        logger.info('五视角云裁剪 {} 点',real['selected'])
    records = renal(cfg)
    save(args.out/'usforce.json',records)
    logger.info('{} 条轨迹',len(records['episodes']))


if __name__=='__main__':
    main()
