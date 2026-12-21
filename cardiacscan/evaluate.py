"""读取 schema 2 的逐拍证据，区分观测、参考、实际执行与图像质量。"""
import argparse
import csv
import json
from pathlib import Path

from loguru import logger
import numpy as np

from .common import ROOT, save

HZ = 125


def table(path, images=False):
    with path.open(encoding='utf8',newline='') as f:
        reader = csv.reader(f)
        fields = next(reader)
        rows = []
        for row in reader:
            if len(row)!=len(fields):
                raise ValueError(f'记录列数不一致 {path}')
            if not images:
                row[1] = int(row[1]=='follow')
            rows.append([float(x) if x!='' else np.nan for x in row])
    if not rows:
        raise ValueError(f'无样本 {path}')
    data = dict(zip(fields,np.asarray(rows).T,strict=True))
    for key,col in data.items():
        if np.isinf(col).any() or (np.isnan(col).any() and key not in ('interval_s','phi_deg')):
            raise ValueError(f'非有限字段 {key}')
    return data


def summary(x):
    return dict(mean=np.mean(x),max=np.max(x),median=np.median(x),p95=np.percentile(x,95))


def timing(s,mask):
    rt,cam,force = (s[k][mask] for k in ('rtde_s','rgbd_s','force_source_s'))
    reference = s['reference_s'][mask]
    streams = np.array([rt,cam,force])
    if np.min(np.diff(streams,axis=1)) < -1e-8 or (streams>rt+1e-8).any():
        raise ValueError('时间倒退或观测来自未来')
    return dict(reference_frames=len(np.unique(reference)),depth_frames=len(np.unique(cam)),
                triple_span_ms=summary(np.ptp(streams,axis=0)*1000),
                reference_age_ms=summary((rt-reference)*1000),
                force_age_ms=summary((rt-force)*1000),
                force_received_gap_ms=np.max(np.abs(force-s['force_s'][mask]))*1000)


def following(s,mask):
    if not np.any(mask):
        raise ValueError('无可评价的跟随区间')
    force = s['force_n'][mask]
    target = s['target_n'][mask]
    err = np.abs(force-target)
    lateral = s['truth_lateral_mm'][mask]
    return dict(count=len(force),force_n=summary(force),target_n=summary(target),
                force_abs_error_n=summary(err),in_band=np.mean(err<=.3*target),
                tangential_mm=summary(lateral),tangential_rms_mm=np.sqrt(np.mean(lateral**2)),
                tilt_deg=summary(s['tilt_deg'][mask]),compensation=np.mean(s['compensating'][mask]))


def image_metrics(im,ctrl):
    active = np.isfinite(im['phi_deg'])
    steering = im['steering_deg']
    if not np.all(np.diff(im['frame'])==1):
        raise ValueError('跟随期间图像索引不连续')
    if np.max(np.abs(steering))>ctrl['max_steer_deg']+1e-8:
        raise ValueError('超出图像转角限幅')
    return dict(count=len(active),valid=int(active.sum()),fraction=np.mean(active),
                gray=np.mean(im['gray']),gray_padded=np.mean(im['gray_padded']),
                coverage=np.mean(im['box_coverage']),direct=np.mean(im['direct_fraction']),
                min_sector=np.mean(im['min_sector_coverage']),
                abs_phi_deg=np.mean(abs(im['phi_deg'][active])) if active.any() else None,
                abs_steer_deg=np.mean(abs(steering)),
                saturated=np.mean(np.isclose(np.abs(steering),ctrl['max_steer_deg'])))


def verify_servo(s,report):
    if not np.array_equal(s['tick'],np.arange(1,report['steps']+1)):
        raise ValueError('记录丢拍')
    np.testing.assert_allclose(np.diff(s['rtde_s']),1/HZ,atol=1e-8,rtol=0)
    np.testing.assert_allclose(s['interval_s'][:-1],1/HZ,atol=1e-8,rtol=0)
    if (np.diff(s['arc_mm'])< -1e-8).any():
        raise ValueError('进给回退')
    if report['released'] and report['last_gap_mm']<40:
        raise ValueError('卸载净空复核失败')
    if report['reached'] and abs(report['length_mm']-s['arc_mm'][-1])>1e-6:
        raise ValueError('到达标志与弧长不一致')
    if report['options']['frozen'] and np.max(abs(s['arc_mm']))>1e-8:
        raise ValueError('冻结对照意外进给')


def evaluate(path):
    with (path/'summary.json').open(encoding='utf8') as f:
        report = json.load(f)
    if report.get('schema')!=2:
        raise ValueError('仅接受从反馈正运动学记录实际位姿的 schema 2')
    s = table(path/'servo.csv')
    verify_servo(s,report)
    mask = s['stage']==1
    ctrl = report['config']
    opts = report['options']
    im = table(path/'images.csv',True)
    result = {k:report[k] for k in ('length_mm','arc_mm','reached','released','last_gap_mm',
                                     'vision_after_contact','checks','steps','force_samples')}
    result.update(task=opts['kidney'],isc=opts['isc'],icp=opts['icp'],motion=opts['motion'],
                  time=timing(s,mask),follow=following(s,mask),image=image_metrics(im,ctrl),
                  eligible=False,standard_plane_success=None)
    on = mask & (s['compensating']==1)
    if on.any():
        result['compensation_start_s'] = s['tick'][on][0]/HZ
        result['compensated'] = following(s,on)
    if opts['motion']:
        start = ctrl['start_motion_s']
        end = start+ctrl['motion_period_s']
        first = mask & (s['tick']/HZ>=start) & (s['tick']/HZ<end)
        if first.sum()==round((end-start)*HZ):
            result['first_period'] = following(s,first)
    if opts['icp']:
        samples = np.loadtxt(path/'icp.csv',delimiter=',',ndmin=2)
        if not np.isfinite(samples).all():
            raise ValueError('ICP 数据非有限')
        result['registration'] = dict(count=len(samples),center_mm=summary(samples[:,1]),
                                      fit_mm=summary(samples[:,2]))
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('runs',nargs='+',type=Path)
    cli.add_argument('--out',type=Path,default=ROOT/'results/renal/summary.json')
    args = cli.parse_args()
    results = {}
    for p in args.runs:
        if p.name in results:
            raise ValueError('重复组名')
        data = evaluate(p)
        results[p.name] = data
        logger.info('{} 行程 {:.3f} mm，法向力 MAE {:.3f} N，跟随期切向 RMS {:.3f} mm，图像有效 {:.1%}',
                    p.name,data['arc_mm'],data['follow']['force_abs_error_n']['mean'],
                    data['follow']['tangential_rms_mm'],data['image']['fraction'])
    args.out.parent.mkdir(parents=True,exist_ok=True)
    save(args.out,results)


if __name__=='__main__':
    main()
