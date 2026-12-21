"""在同一仿体时基上复核并排接触跟随对照。只读取已经结束的离线采集。"""
import argparse
import csv
from pathlib import Path
import subprocess

from loguru import logger
import numpy as np

from .common import ROOT, save, setup, simulator
from .evaluate import HZ, table
from .media_audit import check_recording, decode_samples, video_stream
from .render import ffmpeg_command
from .visual.recording import Recording


class Period:
    def __init__(self, folder, cfg, route, frozen):
        self.rec = Recording(folder, cfg, route)
        record = self.rec.info
        opts, ctrl = record['options'], record['config']
        if not record['released'] or record['reached']==frozen or record['vision_after_contact']==frozen:
            raise ValueError('终点、卸载或接触后参考状态不符')
        if opts['frozen']!=frozen or not opts['motion'] or opts['isc'] or not opts['icp']:
            raise ValueError('需要冻结与在线各一组运动 ICP，均关闭图像转角控制')
        self.start = ctrl['start_motion_s']
        self.duration = ctrl['motion_period_s']
        self.tick0 = round(HZ*self.start)
        self.servo = table(folder/'servo.csv')
        mask = (self.servo['tick']>=self.tick0) & (self.servo['tick']<self.tick0+round(self.duration*HZ))
        self.errors = self.servo['truth_lateral_mm'][mask]
        self.rms = float(np.sqrt(np.mean(self.errors**2)))
        if len(self.errors)!=round(self.duration*HZ) or not np.all(self.servo['stage'][mask]):
            raise ValueError('运动首周期未全部处于扫查阶段')
        if self.errors.min()<0 or self.errors.max()>8:
            raise ValueError('偏差溢出绘图范围')
        refs = self.servo['reference_s'][mask]
        cams = self.servo['rgbd_s'][mask]
        if len(np.unique(refs))!=(1 if frozen else len(np.unique(cams))):
            raise ValueError('本周期视觉参考更新次数异常')

    def read(self, packet):
        j = int(packet['tick'])-1
        if self.servo['tick'][j]!=j+1:
            raise ValueError('控制时钟不连续')
        return (self.servo['truth_lateral_mm'][j], packet['force_n'], packet['arc_mm'],
                packet['rtde']-packet['reference'])


def check_pair(runs, fps):
    a, b = [r.rec.info for r in runs]
    source = ('trusted','trusted_settings') if 'trusted' in a else ('usforce_sha256',)
    for key in ('config', 'route_sha256', *source, 'sources', 'tracker', 'renal_sources', 'kidney'):
        if a[key]!=b[key]:
            raise ValueError(f'对照条件不一致 {key}')
    for key in ('kidney', 'length', 'lanes', 'raw'):
        if a['options'][key]!=b['options'][key]:
            raise ValueError(f'对照工况不一致 {key}')
    if a['options'].get('fixed_force',False)!=b['options'].get('fixed_force',False):
        raise ValueError('视觉跟随比较要求调力配置相同')
    start, hz = runs[0].start, runs[0].rec.hz
    if fps<1 or hz%fps or HZ%fps or start*hz!=round(start*hz):
        raise ValueError('需整数同步抽帧')
    return np.arange(round(runs[0].duration*fps))*(hz//fps)+round(start*hz)


def packets_for(runs, key):
    p, q = [r.rec.packet(int(key)) for r in runs]
    if p['tick']!=q['tick'] or not np.array_equal(p['motion'], q['motion']):
        raise ValueError('两次拍摄的时钟或仿体位姿不一致')
    if p['stage']!='follow' or q['stage']!='follow':
        raise ValueError('首周期未全部处于扫查阶段')
    return p, q


def render(args, cfg, runs, ids):
    from renal_sim.io import config
    from renal_sim.rig import Rig
    from .visual.comparison import SIZE, background, frame
    from .visual.gpu import Scene
    scene = Scene(Rig(cfg['lmr'], config()), simulator(cfg), runs[0].rec.info['config'], SIZE,
                  native=runs[0].rec.model(cfg))
    tmp = args.out.with_suffix('.part.mp4')
    bg = background(runs)
    try:
        if args.at is not None:
            key = ids[round(args.at*args.fps)]
            img, _ = frame(bg, scene, runs, packets_for(runs, key), args.gain)
            img.save(args.out)
            return
        fields = ['tangent_mm', 'force_n', 'arc_mm', 'ref_age_s']
        with subprocess.Popen(ffmpeg_command(args, tmp), stdin=subprocess.PIPE) as proc:
            with proc.stdin as pipe, args.out.with_suffix('.frames.csv').open('w', newline='', encoding='utf8') as f:
                rows = csv.writer(f)
                rows.writerow(['frame','source_index','tick']+[k+'_'+v for k in 'AB' for v in fields])
                for j, key in enumerate(ids):
                    pair = packets_for(runs, key)
                    img, data = frame(bg, scene, runs, pair, args.gain)
                    rows.writerow([j, key, pair[0]['tick'], *data])
                    pipe.write(img.tobytes())
            if proc.wait():
                raise RuntimeError('对照视频编码失败')
        tmp.replace(args.out)
    finally:
        scene.close()


def audit(args, runs, ids, cfg):
    from .visual.comparison import SIDES, ECHO_BOX
    stream = video_stream(args.out)
    if int(stream['nb_frames'])!=len(ids) or abs(float(stream['duration'])-runs[0].duration)>.001:
        raise ValueError('对照片段长度不符')
    meta = dict(stream=stream, display_gain=args.gain, start_s=runs[0].start, fps=args.fps,
                **runs[0].rec.display_meta())
    values = np.loadtxt(args.out.with_suffix('.frames.csv'), delimiter=',', skiprows=1, ndmin=2)
    if len(values)!=len(ids):
        raise ValueError('逐帧台账不全')
    for j, key in enumerate(ids):
        pair = packets_for(runs, key)
        expected = [j, key, pair[0]['tick'], *runs[0].read(pair[0]), *runs[1].read(pair[1])]
        np.testing.assert_allclose(values[j], expected, rtol=0, atol=1e-9)
    dx, top, size = ECHO_BOX
    for k, run in enumerate(runs):
        record = check_recording(run.rec, cfg)
        box = (SIDES[k]+dx, top, size)
        pixels = decode_samples(args.out, ids, run.rec, meta, args.interval, box)
        if pixels['max_frame_mae']>args.max_mae:
            raise ValueError(f'回读灰度误差过大 {pixels}')
        meta['AB'[k]] = dict(record=record, rms_mm=run.rms, **pixels)
    save(args.out.with_suffix('.json'), meta)
    logger.info('接触后跟随对照通过同步检查 {}', meta)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--config', type=Path, default=ROOT/'config.yaml')
    cli.add_argument('--route', type=Path, required=True)
    cli.add_argument('--frozen', type=Path, required=True)
    cli.add_argument('--live', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--at', type=float, help='仅输出距运动开始指定秒数的 PNG')
    cli.add_argument('--fps', type=int, default=25)
    cli.add_argument('--codec', choices=['libx264','h264_nvenc'], default='libx264')
    cli.add_argument('--ffmpeg', default='ffmpeg')
    cli.add_argument('--threads', type=int, default=3)
    cli.add_argument('--gain', type=float)
    cli.add_argument('--quality', type=int, default=17)
    cli.add_argument('--interval', type=int, default=25)
    cli.add_argument('--max-mae', type=float, default=3.)
    cli.add_argument('--check-only', action='store_true')
    args = cli.parse_args()
    cfg = setup(args.config)
    runs = [Period(args.frozen, cfg, args.route, True), Period(args.live, cfg, args.route, False)]
    args.trusted = bool(runs[0].rec.native)
    if args.gain is None:
        args.gain = 1. if args.trusted else 1.7
    ids = check_pair(runs, args.fps)
    if args.at is not None and (args.at<0 or round(args.at*args.fps)>=len(ids) or args.check_only):
        cli.error('定格时间越界或模式不符')
    if args.out.suffix.lower()!=('.png' if args.at is not None else '.mp4'):
        cli.error('视频使用 MP4，定格使用 PNG')
    if args.interval<=0 or args.max_mae<=0 or args.gain<=0:
        cli.error('间隔、灰度误差阈值和增益需要为正')
    if not args.check_only:
        if args.out.exists():
            cli.error('输出已存在')
        args.out.parent.mkdir(parents=True, exist_ok=True)
        render(args, cfg, runs, ids)
    if args.at is None:
        audit(args, runs, ids, cfg)


if __name__=='__main__':
    main()
