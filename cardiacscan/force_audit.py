"""离线逐拍核对真机工程的调力输入、权重、目标与固定力对照。"""
import argparse
from pathlib import Path
import json

import numpy as np
from loguru import logger

from .common import save
from .evaluate import HZ, table, verify_servo


def trace_check(path, control, s, follow, *, force_hz, frozen=False):
    with path.open(encoding='utf8') as f:
        trace = np.genfromtxt(f, delimiter=',', names=True, ndmin=1)
    np.testing.assert_array_equal(trace['tick'], s['tick'][follow])
    for key in ('target_n', 'force_n'):
        np.testing.assert_array_equal(trace[key], s[key][follow])
    expected = s['tick'][follow].astype(np.int64)*force_hz//HZ
    if not np.array_equal(trace['source_index'],expected) or (np.diff(expected)<=0).any():
        raise ValueError('当前验证工况要求每拍使用该时刻最新的力包')
    e, weight = trace['tangent_m'], trace['blend']
    valid = np.isfinite(e)
    for key in ('tangent_m','blend','minimum_n'):
        if np.isinf(trace[key]).any() or not np.array_equal(valid, np.isfinite(trace[key])):
            raise ValueError('调力记录缺损')
    nominal, minimum, beta = (control[k] for k in ('nominal_n','minimum_n','beta_per_m'))
    np.testing.assert_allclose(trace['target_n'][~valid], nominal, atol=1e-10, rtol=0)
    if frozen:
        if (np.any(s['arc_mm'][follow]!=0.) or len(np.unique(s['reference_s'][follow]))!=1
                or valid.any() or control['timed']):
            raise ValueError('冻结对照要求固定参考、零进给且无调力输入')
        return dict(adapted_ticks=0,reason='frozen_scan_removed')
    if beta is None:
        if valid.any():
            raise ValueError('固定力分支存在调力权重')
        return dict(adapted_ticks=0)
    # 切入 follow 的第一拍由 settle 产生。后续每拍从标称力重新计算。
    if not np.all(valid[1:]) or not valid.any() or (e[valid]<0).any():
        raise ValueError('调力输入不连续或切向误差异常')
    np.testing.assert_allclose(trace['minimum_n'][valid], minimum, atol=1e-12, rtol=0)
    remain = np.exp(-beta*e[valid])
    np.testing.assert_allclose(weight[valid], 1-remain, atol=1e-12, rtol=0)
    estimate = minimum+(nominal-minimum)*remain
    diff = abs(trace['target_n'][valid]-estimate)
    if diff.max()>1e-10:
        raise ValueError('根据真机控制器输出复算的目标力不一致')
    return dict(adapted_ticks=int(valid.sum()), maximum_input_mm=1000*e[valid].max(),
                max_blend=weight[valid].max(), max_formula_error_n=diff.max())


def window(s, mask, nominal):
    force, target, lateral = (s[key][mask] for key in ('force_n','target_n','truth_lateral_mm'))
    if not len(target):
        raise ValueError('分析窗口无反馈')
    j = int(np.argmin(target))
    return dict(ticks=len(target), target_min_n=target[j], target_max_n=target.max(),
                target_mean_n=target.mean(), minimum_at_s=s['tick'][mask][j]/HZ,
                force_at_target_min_n=force[j], force_min_n=force.min(), force_max_n=force.max(),
                peak_at_s=s['tick'][mask][np.argmax(force)]/HZ,
                force_mean_n=force.mean(), mae_to_target_n=abs(force-target).mean(),
                mae_to_nominal_n=abs(force-nominal).mean(), tangent_rms_mm=np.sqrt(np.mean(lateral**2)))


def common_ticks(live,fixed,nominal,drop):
    """两次跟随的切入、结束可能相差几拍，只取两组都在跟随的同一时刻。"""
    if not np.isfinite(drop) or drop<=0:
        raise ValueError('降力统计阈值必须为正')
    ticks = np.intersect1d(live['tick'][live['stage']==1],fixed['tick'][fixed['stage']==1])
    if not len(ticks):
        raise ValueError('没有共同跟随拍')
    a,b = (np.searchsorted(s['tick'],ticks) for s in (live,fixed))
    distance = abs(live['arc_mm'][a]-fixed['arc_mm'][b])
    return dict(ticks=len(ticks),start_s=ticks[0]/HZ,end_s=ticks[-1]/HZ,max_arc_delta_mm=distance.max(),
                drop_n=drop,target_drop_ticks=int(np.count_nonzero(live['target_n'][a]<nominal-drop)),
                adaptive=window(live,a,nominal),fixed=window(fixed,b,nominal))


def inspect(path,*,keep_servo=False):
    with (path/'summary.json').open(encoding='utf8') as f:
        report = json.load(f)
    if not (report['reached'] and report['released'] and report['vision_after_contact']):
        raise ValueError('需要已完成的连续在线扫查')
    s = table(path/'servo.csv')
    verify_servo(s,report)
    mask = s['stage']==1
    control = report.get('force_control')
    nominal = control['nominal_n'] if control else s['target_n'][mask][0]
    start = report['config']['start_motion_s']
    end = start+report['config']['motion_period_s']
    first = mask & (s['tick']>=round(start*HZ)) & (s['tick']<round(end*HZ))
    if not report['options']['motion'] or first.sum()!=round((end-start)*HZ):
        raise ValueError('没有运动首个完整周期')
    result = dict(follow=window(s,mask,nominal), first_period=window(s,first,nominal),
                  control=control, trace=None, arc_mm=report['arc_mm'])
    if report['options'].get('force_trace'):
        result['trace'] = trace_check(path/'force_trace.csv',control,s,mask,force_hz=report['config']['force_hz'])
    return (report,result,s) if keep_servo else (report,result)


def compare_trials(adaptive,fixed,drop=.1):
    (a, u, live), (b, v, baseline) = [inspect(p,keep_servo=True) for p in (adaptive,fixed)]
    if a.get('kernel')!=b.get('kernel'):
        raise ValueError('两组接触计算内核不同')
    source = ('trusted','trusted_settings') if 'trusted' in a else ('usforce_sha256',)
    for key in ('sources','config','isc','kidney','tracker','route_sha256','renal_sources',*source):
        if a[key]!=b[key]:
            raise ValueError(f'对照输入不一致 {key}')
    for key in set(a['options'])|set(b['options']):
        if key not in ('out','fixed_force') and a['options'][key]!=b['options'][key]:
            raise ValueError(f'对照选项不一致 {key}')
    ac, bc = u['control'], v['control']
    if (ac['timed'] or ac['beta_per_m'] is None or dict(ac,beta_per_m=None)!=bc
            or a['options']['fixed_force'] or not b['options']['fixed_force']):
        raise ValueError('对照组配置不符')
    if not u['trace']['adapted_ticks'] or v['trace']['adapted_ticks']:
        raise ValueError('调力拍数不符合实验设置')
    paired = common_ticks(live,baseline,ac['nominal_n'],drop)
    return dict(adaptive=u, fixed=v, paired=paired)


def compare(directory,task,drop=.1):
    return compare_trials(directory/('adaptive_'+task),directory/('fixed_'+task),drop)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--folder', type=Path, required=True, help='suite force 的目录')
    cli.add_argument('--recordings', type=Path, nargs='*', default=[])
    cli.add_argument('--full-pairs', action='store_true',help='含图像反馈的八线自适应与固定力配对')
    cli.add_argument('--drop-n',type=float,default=.1,help='仅用于统计共同跟随拍中目标力下调超过多少牛顿')
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    results = {task:compare(args.folder,task,args.drop_n) for task in ('long','transverse')}
    if args.full_pairs:
        for axis in ('long','transverse'):
            name = 'full_'+axis
            results[name] = compare_trials(args.folder/(name+'_isc'),args.folder/(name+'_fixed'),args.drop_n)
    for run in args.recordings:
        if run.name in results:
            raise ValueError('组名重复')
        results[run.name] = inspect(run)[1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, results)
    logger.info('力目标和反馈核验通过 {}',args.out)


if __name__=='__main__':
    main()
