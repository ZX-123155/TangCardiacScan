"""将到达、调力、技术质量和解剖代理分开。只接受经核对的本地病例和实测反馈记录。"""
import argparse
from pathlib import Path

import numpy as np
from loguru import logger

from ..common import ROOT,load,save,setup
from ..evaluate import evaluate,table
from ..force_audit import trace_check
from ..loop import source_hashes
from ..paired import sample,stats
from .source import directory,sha


def streak(flags,ticks,required):
    edges = np.flatnonzero(np.diff(np.r_[0,np.asarray(flags,dtype=int),0])).reshape(-1,2)
    if not len(edges):
        return dict(count=0,rate=0.,longest=0,first_s=None,held=False,segments=0,example_index=None)
    lengths = edges[:,1]-edges[:,0]
    stable = edges[lengths>=required]
    i = int(np.argmax(lengths))
    mid = int((edges[i,0]+edges[i,1]-1)//2)
    return dict(count=int(lengths.sum()),rate=float(np.mean(flags)),longest=int(lengths[i]),
                first_s=float(ticks[stable[0,0]+required-1]/125) if len(stable) else None,
                held=bool(lengths[-1]>=required and edges[-1,1]==len(flags)),segments=len(stable),
                example_index=mid)


def readout(im,report):
    opts = report['options']
    thresholds = report['trusted']['parameters']['eval']
    flags = ['technical']
    keys = ['native_coverage','image_iq','pelvis_mm','mask_span_mm']
    if opts['kidney']=='long':
        flags += ['joint','dual','pole_check']
        keys += ['angle_rad','center_mm','span_ratio']
        for a,b in zip(flags,flags[1:]):
            if np.any(im[b]>im[a]):
                raise ValueError(f'{b} 通过但 {a} 未通过')
    tech = ((im['native_coverage']>=thresholds['min_coverage']) & (im['image_iq']>=thresholds['quality'])
            & (im['fem_force_n']>=thresholds['min_force_n']))
    np.testing.assert_array_equal(tech,im['technical'])
    if not opts['isc'] and im['steering_deg'].any():
        raise ValueError('关闭图像伺服时出现转角指令')
    result = {k:float(np.mean(im[k])) for k in keys}
    for key in flags:
        stat = streak(im[key],im['tick'],thresholds['stable_frames'])
        mid = stat.pop('example_index')
        if mid is not None:
            stat['example_frame'] = int(im['frame'][mid])
            stat['example_s'] = float(im['tick'][mid])/125
        result[key] = stat
    result.update(steer_changes=int(np.count_nonzero(np.diff(im['steering_deg']))),
                  stable_frames=thresholds['stable_frames'],sample_hz=report['config']['image_hz'])
    return result


def verify_inputs(inputs,case,info,evidence,hashes):
    src = info['trusted']
    if (src['case']!=case or src['original']!=evidence[case]['source']
            or src['prepared']!=evidence[case]['prepared']):
        raise ValueError(f'{case} 采集与核验数据不一致')
    if info['sources']!=hashes:
        raise ValueError('真机控制工程的现场配置或代码发生变化')
    plan = inputs/'plans'/(info['options']['kidney']+'.npz')
    if info['route_sha256']!=sha(plan):
        raise ValueError('路径散列有变')
    if (info['vision_after_contact']==info['options']['frozen'] or not info['released']
            or info['reached']==info['options']['frozen']):
        raise ValueError('视觉开关、行程完成或卸载标志不符')


def check_reference(servo,frozen):
    phase = servo['stage']==1
    stamps = servo['reference_s'][phase]
    depth = servo['rgbd_s'][phase]
    if len(stamps)==0 or np.any(np.diff(depth)<0.) or np.any(stamps>depth+1e-10):
        raise ValueError('无跟随数据、深度时钟回退或引用了未来帧')
    if frozen:
        if len(np.unique(stamps))!=1 or len(np.unique(depth))<=1:
            raise ValueError('冻结对照应固定参考，深度流仍要刷新')
    else:
        np.testing.assert_allclose(stamps,depth,rtol=0,atol=1e-10)
    return dict(ticks=len(stamps),matches=int(np.count_nonzero(abs(stamps-depth)<=1e-10)),
                max_delay_ms=float(1000*np.max(depth-stamps)))


def summarize(inputs,path,evidence,hashes):
    report = load(path/'summary.json')
    opt = report['options']
    verify_inputs(inputs,opt['case'],report,evidence,hashes)
    servo = table(path/'servo.csv')
    image = table(path/'images.csv',True)
    d = evaluate(path)
    d['case'] = opt['case']
    d['reference_check'] = check_reference(servo,opt['frozen'])
    d['quality'] = readout(image,report)
    d['mechanics'] = report['mechanics']
    if opt['force_trace']:
        d['adaptive'] = trace_check(path/'force_trace.csv',report['force_control'],servo,servo['stage']==1,
                                    force_hz=report['config']['force_hz'],frozen=opt['frozen'])
    for check in ('field_check','wrench_check'):
        if (path/(check+'.json')).exists():
            d[check] = load(path/(check+'.json'))
    w = d.get('wrench_check')
    if w and (w['source_sha']!=sha(path/'contact.f64') or w['samples']!=report['force_samples']):
        raise ValueError('六轴证据摘要或包数与采集不符')
    field = d.get('field_check')
    if field and (field['grid_sha']!=report['trusted']['extension']['full/grid.npy']
                  or field['frames']!=report['capture_frames']):
        raise ValueError('三维单元网格或帧数与采集不符')
    gate = path/'gate_check.json'
    if gate.is_file():
        onset = load(gate)
        if onset['source_sha']!=sha(path/'servo.csv') or onset['max_servo_error']>1e-9:
            raise ValueError('运动触发复演与控制轨迹不符')
        np.testing.assert_allclose(onset['filtered'][-1]['time_s']+report['config']['start_motion_s'],
                                   d['compensation_start_s'],rtol=0,atol=1e-10)
        d['gate'] = onset
    return d


def full_pair(base,enabled,pitch):
    reports = [load(folder/'summary.json') for folder in (base,enabled)]
    a,b = reports
    for k in ('trusted','trusted_settings','config','force_control','isc','kidney','tracker',
              'route_sha256','sources','renal_sources','length_mm','kernel'):
        if a.get(k)!=b.get(k):
            raise ValueError(f'配对源不一致 {k}')
    opt = [{k:v for k,v in r['options'].items() if k not in ('isc','out')} for r in reports]
    if opt[0]!=opt[1] or a['options']['isc'] or not b['options']['isc']:
        raise ValueError('配对实验必须仅改变 ISC')
    arc = np.arange(pitch/2,a['length_mm'],pitch)
    tolerance = 2*a['config']['speed_mm_s']/a['config']['image_hz']
    (x,dx),(y,dy) = [sample(path,arc,tolerance) for path in (base,enabled)]
    paired = stats(x,y,np.ones(len(arc),bool),a['config']['max_steer_deg'])
    result = dict(samples=len(arc),pitch_mm=pitch,max_arc_error_mm=max(dx,dy),steering=paired)
    keys = ['gray','gray_padded','box_coverage','pelvis_mm','image_iq','mask_span_mm','tick']
    if a['options']['kidney']=='long':
        keys += ['angle_rad','center_mm','span_ratio','joint','dual','pole_check']
    for key in keys:
        change = y[key]-x[key]
        result[key] = dict(off=x[key].mean(),on=y[key].mean(),delta=change.mean(),max_abs=np.max(abs(change)))
    return result


def collect(root,cfg,group,inputs):
    source = directory(cfg)
    evidence = load(inputs/'integrity.json')
    hashes = source_hashes(cfg)
    case_ids = load(source/'config.yaml')['cases']
    labels = {'full':['full_long_base','full_long_isc','full_transverse_base','full_transverse_isc'],
              'short':[f'{k}_{a}' for k in ('adaptive','fixed','frozen') for a in ('long','transverse')],
              'full_fixed':['full_long_fixed','full_transverse_fixed']}
    labels['motion'] = [f'{m}_{a}' for m in ('static',*cfg['motion_cases']) for a in ('long','transverse')]
    for kind in ('cases','cases_base'):
        labels[kind] = [f'{kind}/{key}_{a}' for key in case_ids for a in ('long','transverse')]
    rows = {}
    for name in labels[group]:
        row = summarize(inputs,root/name,evidence,hashes)
        rows[name] = row
        scope = row['quality']
        logger.info('{} {:.1f} mm，力 MAE {:.4f} N，切向 RMS {:.3f} mm，技术通过 {:.2%}，双标注最长 {}',
                    name,row['arc_mm'],row['follow']['force_abs_error_n']['mean'],
                    row['follow']['tangential_rms_mm'],scope['technical']['rate'],
                    str(scope['dual']['longest'])+' 帧' if 'dual' in scope else '不适用')
    if group=='short':
        for axis in ('long','transverse'):
            frozen,fixed,live = [rows[f'{name}_{axis}'] for name in ('frozen','fixed','adaptive')]
            for row in (frozen,fixed):
                target = row['first_period']['target_n']
                if target['max']!=10. or target['mean']!=10. or row['adaptive']['adapted_ticks']:
                    raise ValueError('固定 10 N 对照输入异常')
            rows[axis+'_matched_rms_mm'] = {
                name:row['first_period']['tangential_rms_mm']
                for name,row in zip(('frozen','online_fixed','online_adaptive'),(frozen,fixed,live),strict=True)}
    if group=='full':
        for task in ('long','transverse'):
            rows[task+'_paired'] = full_pair(root/f'full_{task}_base',root/f'full_{task}_isc',
                                            cfg['path']['step_mm'])
    if group=='cases_base':
        for name in labels[group]:
            rows[name+'_paired'] = full_pair(root/name,root/'cases'/Path(name).name,cfg['path']['step_mm'])
    save(root/(group+'_results.json'),rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--root',type=Path,default=ROOT/'results/trusted')
    cli.add_argument('--inputs',type=Path,default=ROOT/'results/trusted',help='含 plans 和 integrity.json')
    cli.add_argument('--groups',nargs='+',choices=['short','full','cases','full_fixed','cases_base','motion'],
                     default=['short','full','cases'])
    args = cli.parse_args()
    cfg = setup()
    for group in args.groups:
        collect(args.root,cfg,group,args.inputs)
