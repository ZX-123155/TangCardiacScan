"""按相同计划弧长取最近实测帧，检查图像可计算比例的变化来自哪些位置。"""
import argparse
import json
from pathlib import Path
import hashlib

from loguru import logger
import numpy as np

from .common import ROOT, save
from .evaluate import table


def closest(axis, targets):
    if len(axis)<2 or not np.isfinite(axis).all() or (np.diff(axis)<0).any():
        raise ValueError('弧长序列无效')
    right = np.clip(np.searchsorted(axis, targets), 1, len(axis)-1)
    return np.where(abs(axis[right-1]-targets)<=abs(axis[right]-targets), right-1, right)


def sample(folder, targets, tolerance):
    image = table(folder/'images.csv', images=True)
    idx = closest(image['arc_mm'], targets)
    error = abs(image['arc_mm'][idx]-targets)
    if error.max()>tolerance or np.any(np.diff(idx)<=0):
        raise ValueError('匹配偏差过大或重复取帧')
    return {k:v[idx] for k,v in image.items()}, float(error.max())


def check_conditions(base, treatment, route):
    info = []
    for path in (base, treatment):
        with (path/'summary.json').open(encoding='utf8') as f:
            r = json.load(f)
        opts = r['options']
        if r['schema']!=2 or not (r['reached'] and r['released'] and r['vision_after_contact']):
            raise ValueError('未完成全程或接触后视觉参考异常')
        if opts['lanes']!=[1,8] or opts['length'] is not None or opts['frozen'] or not opts['icp']:
            raise ValueError('需要相同的完整在线 ICP 扫查')
        info.append(r)
    a,b = info
    for k in ('route_sha256','usforce_sha256','sources','renal_sources','tracker','config','kidney','length_mm'):
        if a[k]!=b[k]:
            raise ValueError(f'配对条件不一致 {k}')
    for k in ('kidney','motion','raw'):
        if a['options'][k]!=b['options'][k]:
            raise ValueError(f'配对选项不一致 {k}')
    if a['options'].get('fixed_force',False)!=b['options'].get('fixed_force',False):
        raise ValueError('图像配对时调力策略必须相同')
    if a['options']['isc'] or not b['options']['isc']:
        raise ValueError('应先提供无转角修正的基线，再提供图像伺服组')
    for k in set(a['isc']) | set(b['isc']):
        if k!='rule' and a['isc'].get(k)!=b['isc'].get(k):
            raise ValueError(f'图像伺服参数不一致 {k}')
    with route.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=a['route_sha256']:
            raise ValueError('计划文件已经变化')
    return b


def stats(b, t, ids, angle):
    before, after = [np.isfinite(d['phi_deg'][ids]) for d in (b,t)]
    diff = t['gray'][ids]-b['gray'][ids]
    support = t['box_coverage'][ids]-b['box_coverage'][ids]
    saturation = np.isclose(np.abs(t['steering_deg'][ids]), angle)
    return dict(n=int(ids.sum()), before=int(before.sum()), after=int(after.sum()),
                gained=int((~before & after).sum()), lost=int((before & ~after).sum()),
                both=int((before & after).sum()), neither=int((~before & ~after).sum()),
                delta_gray_mean=diff.mean(), delta_gray_median=np.median(diff),
                delta_support_mean=support.mean(), brighter_fraction=np.mean(diff>0),
                saturated_count=int(saturation.sum()), saturated_invalid=int((saturation & ~after).sum()))


def paired(base, treatment, route, step, tolerance):
    info = check_conditions(base, treatment, route)
    targets = np.arange(step/2, info['length_mm'], step)
    if not len(targets):
        raise ValueError('弧长采样点为空')
    b, err_b = sample(base, targets, tolerance)
    t, err_t = sample(treatment, targets, tolerance)
    with np.load(route, allow_pickle=False) as f:
        lanes = f['lane'][closest(f['arc'], targets)]
    limit = info['config']['max_steer_deg']
    by_lane = {int(k):stats(b,t,lanes==k,limit) for k in np.unique(lanes)}
    return dict(baseline=base.name, treatment=treatment.name, rule=info['isc']['rule'],
                step_mm=step, max_error_mm=max(err_b,err_t), by_lane=by_lane,
                all=stats(b,t,np.ones(len(lanes), bool),limit))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--base', type=Path, required=True)
    cli.add_argument('--isc', type=Path, nargs='+', required=True)
    cli.add_argument('--route', type=Path, required=True)
    cli.add_argument('--step', type=float, default=.5)
    cli.add_argument('--tolerance', type=float, default=.015)
    cli.add_argument('--out', type=Path, default=ROOT/'results/renal/paired.json')
    args = cli.parse_args()
    if args.step<=0 or args.tolerance<=0:
        cli.error('步距和容许误差必须为正')
    result = []
    for t in args.isc:
        item = paired(args.base,t,args.route,args.step,args.tolerance)
        result.append(item)
        logger.info('{} 等距配对 {}，匹配最大偏差 {:.4f} mm', t.name, item['all'], item['max_error_mm'])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    save(args.out, result)


if __name__=='__main__':
    main()
