"""按连续区块留出验证集原图，检查重切片是否保留实际图像的伺服方向。"""
import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from loguru import logger
import numpy as np
from scipy.ndimage import map_coordinates

from .common import ROOT, setup, transform, load, save
from .isc import Window


def validation_helpers(cfg):
    path = cfg['renal']/'tools/validate_reslicing.py'
    spec = spec_from_file_location('renal_holdout',path)
    helper = module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


def raw_window(cfg,rc):
    from renal_sim.volumes import tracked_pixels
    sweep = rc['sweep']
    x,z = np.meshgrid(np.arange(224)-sweep['apex_px'][0],np.arange(224)-sweep['apex_px'][1])
    radial = np.array(cfg['audit']['usforce_mm'])/sweep['pitch_mm']+sweep['near_px']
    w = Window(dict(cfg['isc'],angle_deg=2*sweep['half_angle_deg'],radial_mm=radial),x,z)
    fan,plane = tracked_pixels(rc)
    if not fan[w.mask].all():
        raise ValueError('超出示教帧扇区')
    return w,plane[w.mask[fan]]


def retain(rows,keep):
    # 仅保留几何坐标。先创建空白体，再写入允许使用的灰度与接触标志。
    subset = np.zeros_like(rows)
    subset['pose'] = rows['pose']
    subset['stage'][keep] = rows['stage'][keep]
    subset['us'][keep] = rows['us'][keep]
    return subset


def fold(rows,task,keep,test,w,plane,helpers,rc,cfg):
    from renal_sim.volumes import compound
    subset = retain(rows,keep)
    im,support,affine,used = compound(subset,task,rc)
    transforms = helpers.coords(subset,affine,task,rc)
    if np.intersect1d(keep,test).size or np.any(subset['us'][test]):
        raise ValueError('留出帧泄漏')
    for i in test:
        ijk = transform(transforms[i],plane).T
        codes = map_coordinates(support,ijk,order=0,cval=0)
        prediction = map_coordinates(im,ijk,order=1,cval=0)
        actual = w.read(rows['us'][i])
        near = keep[np.argmin(abs(keep-i))]
        neighbor = w.read(rows['us'][near])
        for gate in cfg['audit']['sector_gates']:
            pred = w.read(prediction,valid=codes>0,min_sector=gate)
            # 在原图使用相同可见区域，单独检查支持域裁剪造成的方向改变。
            masked = w.read(rows['us'][i],valid=codes>0,min_sector=gate)
            yield dict(frame=int(i),nearest=int(near),used=used,sector=gate,
                       direct=np.mean(codes==2),coverage=pred.coverage,
                       actual=actual.phi,pred=pred.phi,masked_actual=masked.phi,neighbor=neighbor.phi,
                       gray_error=abs(pred.gray-actual.gray) if np.any(codes) else None)


def describe(rows,key='pred'):
    both = [r for r in rows if r['actual'] is not None and r[key] is not None]
    ref = np.array([r['actual'] for r in both])
    est = np.array([r[key] for r in both])
    error = abs(ref-est)
    return dict(total=len(rows),ref_valid=sum(r['actual'] is not None for r in rows),
                predicted=sum(r[key] is not None for r in rows),paired=len(both),
                same_direction=int(np.sum(np.sign(ref)==np.sign(est))),
                opposite=int(np.sum(ref*est<0)),zero_disagreement=int(np.sum((ref==0)!=(est==0))),
                nonzero_pairs=int(np.sum((ref!=0)&(est!=0))),
                angle_mae_deg=float(error.mean()) if len(both) else None)


def diagnose(records, alpha):
    paired = [r for r in records if r['actual'] is not None and r['pred'] is not None]
    bad = [r for r in paired if r['actual']*r['pred']<0]
    same = [r for r in bad if r['masked_actual'] is not None and r['actual']*r['masked_actual']>0]
    return dict(opposite=len(bad), unchanged_sign_after_mask=len(same),
                opposite_after_mask=sum(r['actual']*(r['masked_actual'] or 0)<0 for r in bad),
                near_one_increment=sum(min(abs(r['actual']),abs(r['pred']))<=alpha+1e-9 for r in bad),
                coverage_median=np.median([r['coverage'] for r in bad]) if bad else None,
                coverage_ge_999=sum(r['coverage']>=.999 for r in bad))


def report(rows,gates,alpha):
    result = []
    for gate in gates:
        rr = [x for x in rows if x['sector']==gate]
        paired = [x for x in rr if all(x[k] is not None for k in ('actual','pred','neighbor'))]
        result.append(dict(min_sector=gate,coverage=np.mean([r['coverage'] for r in rr]),
                           reslice=describe(rr),nearest=describe(rr,'neighbor'),
                           shared_reslice=describe(paired),shared_nearest=describe(paired,'neighbor'),
                           diagnostics=diagnose(rr,alpha)))
    return result


def evaluate(cfg,out):
    from renal_sim.io import config, digest
    rc = config()
    w,plane = raw_window(cfg,rc)
    helpers = validation_helpers(cfg)
    source = cfg['renal']/'data/USForce'
    manifest = load(source/'index.json')
    records,episodes = [],[]
    settings = cfg['audit']
    alpha = w.alpha*cfg['isc']['gain']/2
    for ep in manifest['episodes']:
        if ep['split']!='val':
            continue
        p = source/Path(ep['file']).name
        if digest(p)!=ep['sha256']:
            raise ValueError('校验和异常')
        raw = np.load(p,mmap_mode='r',allow_pickle=False)
        active = np.flatnonzero(raw['stage']>0)
        hashes = {i:hashlib.sha256(raw['us'][i]).digest() for i in active}
        rows = []
        for keep,test in helpers.split(active,settings['blocks'],settings['gap']):
            if set(hashes[i] for i in keep).intersection(hashes[i] for i in test):
                raise ValueError('留块内外存在完全相同的原始图像')
            rows.extend(fold(raw,ep['task'],keep,test,w,plane,helpers,rc,cfg))
        for gate in settings['sector_gates']:
            if sorted(x['frame'] for x in rows if x['sector']==gate)!=active.tolist():
                raise ValueError('验证集计数错误')
        episodes.append(dict(episode=ep['episode'],task=ep['task'],metrics=report(rows,settings['sector_gates'],alpha)))
        records.extend(dict(r,episode=ep['episode']) for r in rows)
        logger.info('第 {} 条完成，{} 帧',ep['episode'],len(active))
    out.mkdir(parents=True,exist_ok=True)
    save(out/'heldout_frames.json',records)
    save(out/'heldout.json',dict(episodes=episodes,rule=cfg['isc']['rule'],
                                summary=report(records,settings['sector_gates'],alpha),
                                source=manifest['revision'],settings=settings))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=ROOT/'results/renal')
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    cli.add_argument('--rule',choices=['edge','central','halves'])
    args = cli.parse_args()
    cfg = setup(args.config)
    if args.rule:
        cfg['isc']['rule'] = args.rule
        args.out = args.out/args.rule
    evaluate(cfg,args.out)
