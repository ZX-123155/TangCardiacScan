"""完整真机控制类按理想时钟推进。输出逐拍反馈、图像指标和终止状态。"""
import argparse
import csv
import hashlib
from pathlib import Path
from threading import Event
import time

from loguru import logger
import numpy as np

from .common import ROOT, setup, save, simulator
from .kidney import Kidney
from .isc import update
from .live import build
from .plant import Clock, Phantom


def source_hashes(cfg):
    base = cfg['lmr']
    files = ['records/phantom_follow_profile_001.yaml','records/vision_tracking.local.yaml',
             'tools/ur5_scan/core.py','experiments/phantom_benchmark/simulation/renal.py']
    files += ['tools/vision_recon/'+name+'.py' for name in (
        'phantom_contact_follow','phantom_contact_force','phantom_follow_control','phantom_follow_kinematics',
        'frozen_surface_scan','phantom_registration','phantom_follow_otg','contact_force_source','follow_handoff','rtde_stream')]
    return {name:hashlib.sha256((base/name).read_bytes()).hexdigest() for name in files}


class Imaging:
    def __init__(self,cfg,args,body):
        self.body,self.ctrl = body,cfg['control']
        self.enabled = args.isc
        if args.source=='trusted':
            from .trusted.imaging import NativeEcho
            self.echo = NativeEcho(cfg,body,args.kidney,args.case)
            self.fields = self.echo.fields
        else:
            self.echo = Kidney(cfg,body,args.kidney)
            self.fields = 'direct_fraction min_sector_coverage gray_padded'
        self.capture = None
        if args.capture:
            from .capture import Capture
            self.capture = Capture(args.out,args.chunk)
        self.last_frame = self.last_update = 0
        self.reading = None
        self.rows = []

    def sense(self,clock,session,arm):
        index = clock.tick*self.ctrl['image_hz']//125
        active = session.approach.phase=='follow'
        if index>self.last_frame and active:
            probe = arm.tcp @ session.mount
            motion = self.body.motion(clock.tick/125)
            tip = motion[:3,:3].T @ (probe[:3,3]-motion[:3,3])*1000
            r = motion[:3,:3].T @ probe[:3,:3]
            self.reading = self.echo.scan(tip,r,self.body.surface.depth>0)
            metrics = self.echo.score()
            self.rows.append([clock.tick,index,(session.scan_motion.arc_m if session.scan_motion else 0.)*1000,self.reading.gray,
                              self.reading.phi,self.reading.coverage,session.watch.steering,*metrics])
        if index>self.last_frame and not active and not self.capture and hasattr(self.echo,'packet'):
            self.body.surface.observe()
        self.last_frame = index
        step = clock.tick*self.ctrl['update_hz']//125
        if self.enabled and active and step>self.last_update and self.reading:
            from tools.vision_recon.phantom_contact_follow import scan_force_band
            f = session.approach.search.target_n
            low,high = scan_force_band(f)
            if low<=session.force_sample.force_base @ session.last_target.normal<=high:
                session.watch.steering = update(session.watch.steering,self.reading,self.ctrl)
        self.last_update = step

    def export(self,path):
        with path.open('w',newline='',encoding='utf8') as f:
            rows = csv.writer(f)
            rows.writerow(('tick frame arc_mm gray phi_deg box_coverage steering_deg '+self.fields).split())
            rows.writerows(self.rows)


def record(clock,session,r,body,measured_probe,src):
    a = session.scan_motion
    arc = a.arc_m if a else 0.
    tip = measured_probe[:3,3]
    target = session.scan_route.target_at(arc,body.reference_truth(clock.tick/125))
    d = tip-target.point
    true_lateral = np.linalg.norm(d-target.normal*(d @ target.normal))
    cosine = np.clip(measured_probe[:3,2] @ -target.normal,-1.,1.)
    tilt = np.degrees(np.arccos(cosine))
    return [clock.tick,r['contact_phase'],arc*1000,r['normal_force_n'],r.get('force_target_n',0.),
            r['actual_gap_m']*1000,true_lateral*1000,tilt,session.watch.steering,
            int(session.scan_pose_monitor.compensating),r['rtde_stamp_s'],r['vision_stamp_s'],
            r['force_received_estimated_monotonic_s'],r.get('command_interval_s'),*tip,
            session.watch.obs.frame.timestamp,clock.start+src.index/src.hz]


def drive(cfg,args,session,arm,src,images,clock,writer,report,trace):
    ctrl,body = cfg['control'],images.body
    stop = Event()
    start = time.perf_counter()
    duration = session.scan_route.length_m/session.scan_speed_m_s
    limit = args.seconds or (120 + 1.5*duration)
    limits = session.approach.limits
    report['force_control'] = dict(nominal_n=limits.force_target_n, minimum_n=limits.adaptive_force_min_n,
                                   beta_per_m=limits.adaptive_force_beta_per_m, timed=session.two_point is not None)
    report.update(schema=2,length_mm=session.scan_route.length_m*1000, checks=session.preflight_checks,
                  tier=session.generator.speed_scale,vision_after_contact=session.vision_after_contact)
    for i in range(1,int(125*limit)+1):
        clock.tick = i
        session.cycle.begin('servo')
        src.sample_until_now(arm.tcp)
        images.sense(clock,session,arm)
        measured_probe = arm.tcp @ session.mount
        if images.capture:
            sample = images.capture.before(arm,images,session,clock,measured_probe)
        # 冻结对照仍采集深度流，控制器可继续使用已锁住的参考。
        session.watch.follow_preview_snapshot()
        r = session.step(arm,arm,stop)
        row = record(clock,session,r,body,measured_probe,src)
        writer.writerow(row)
        if trace is not None and r['contact_phase']=='follow':
            trace.writerow([i,src.index,r.get('force_tangent_error_m'),r.get('force_blend_alpha'),
                            r.get('force_adaptive_min_n'),row[4],row[3]])
        if images.capture:
            images.capture.after(sample,row)
        report.update(steps=i,arc_mm=row[2],last_gap_mm=row[5],stage=row[1],force_samples=src.index)
        if i%ctrl['log_every']==0:
            logger.info('{} 拍 {} 进给 {:.2f} mm，力 {:.2f} N，耗时 {:.1f}s',i,row[1],row[2],row[3],
                        time.perf_counter()-start)
        if r['kind']=='contact_released':
            report.update(released=True,reached=bool(r.get('scan_reached_b')))
            break
        if args.frozen and i>=125*args.unload_at:
            session.contact.unload.set()
    report.update(elapsed_s=time.perf_counter()-start)


def trace_writer(stream):
    writer = csv.writer(stream)
    writer.writerow('tick source_index tangent_m blend minimum_n target_n force_n'.split())
    return writer


def run(cfg,args):
    from contextlib import nullcontext
    out = args.out
    out.mkdir(parents=True,exist_ok=False)
    logger.add(out/'run.log')
    clock = Clock()
    report = dict(reached=False,released=False,sources=source_hashes(cfg),config=cfg['control'],
                  isc=cfg['isc'],options=vars(args))
    with np.load(args.route,allow_pickle=False) as route:
        if str(route['task'])!=args.kidney:
            raise ValueError('肾脏路径和体数据任务不一致')
        registration = route.get('registration_residual_mm')
    if args.source=='trusted':
        from .trusted.mechanics import MovingFEM
        from .trusted.source import provenance
        report['trusted'] = provenance(cfg,args.case)
        report['trusted_settings'] = cfg['trusted']
        body = MovingFEM(cfg,args.motion,registration,fast=args.fast)
        if args.fast:
            from .trusted.accel import SRC,BIN,sha
            report['kernel'] = dict(src=sha(SRC),binary=sha(BIN))
        report['mechanics'] = body.surface.stats
    else:
        body = Phantom(simulator(cfg),cfg['control'],args.motion,registration)
    report['registration_injected'] = registration is not None
    from renal_sim.io import digest
    report['kidney'] = cfg['kidney']
    report['tracker'] = cfg['tracker']
    report['route_sha256'] = digest(args.route)
    if args.source=='usforce':
        report['usforce_sha256'] = digest(cfg['renal']/'data'/(args.kidney+'.npz'))
    report['renal_sources'] = {p:digest(cfg['renal']/p) for p in
                               ('config.yaml','renal_sim/imaging.py','renal_sim/tissue.py','renal_sim/rig.py','renal_sim/judge.py')}
    if args.icp:
        from .tracker import SurfaceTracker
        body.tracker = SurfaceTracker(body,cfg['tracker'])
    images = Imaging(cfg,args,body)
    try:
        trace = (out/'force_trace.csv').open('w',newline='',encoding='utf8') if args.force_trace else nullcontext()
        wrench = nullcontext()
        if args.source=='trusted' and args.force_trace:
            from .trusted.mechanics import WRENCH_FIELDS
            report['wrench_fields'] = WRENCH_FIELDS
            wrench = (out/'contact.f64').open('wb',buffering=1024*1024)
        with trace as dst,wrench as log,clock.installed(),(out/'servo.csv').open('w',newline='',encoding='utf8') as f:
            if log:
                body.log = log
            session,arm,src = build(cfg,body,clock,args)
            writer = csv.writer(f)
            writer.writerow(('tick stage arc_mm force_n target_n gap_mm truth_lateral_mm tilt_deg steer_deg '
                             'compensating rtde_s reference_s force_s interval_s x_m y_m z_m rgbd_s force_source_s').split())
            drive(cfg,args,session,arm,src,images,clock,writer,report,trace_writer(dst) if dst else None)
    except Exception as exc:
        report.update(error=str(exc),fault_tick=clock.tick)
        logger.exception('离线运行停止')
        raise
    finally:
        if body.tracker:
            with (out/'icp.csv').open('w',encoding='utf8',newline='') as f:
                csv.writer(f).writerows(body.tracker.errors)
        if images.capture:
            images.capture.flush()
            report['capture_frames'] = images.capture.total
        images.export(out/'images.csv')
        save(out/'summary.json',report)
    logger.info('终点 {}，卸载 {}',report['reached'],report['released'])
    if not report['released'] or (not args.frozen and not report['reached']):
        raise SystemExit(2)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--route',type=Path)
    cli.add_argument('--source',choices=['trusted','usforce'])
    cli.add_argument('--fast',action='store_true',help='使用已编译且验证的 FEM 反解和行列式内核')
    cli.add_argument('--case',help='本地 TRUSTED 病例标识')
    cli.add_argument('--capture',action='store_true',help='同步保存 50 Hz 超声与场景快照')
    cli.add_argument('--fixed-force',action='store_true',help='仅离线对照，使用真机控制类的固定标称力分支')
    cli.add_argument('--force-trace',action='store_true',help='保存真机控制类返回的切向偏差和调力权重')
    cli.add_argument('--chunk',type=int,default=500)
    cli.add_argument('--kidney',choices=['long','transverse'],default='long')
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    cli.add_argument('--lanes',nargs=2,type=int,default=[1,1])
    cli.add_argument('--length',type=float)
    cli.add_argument('--seconds',type=float)
    cli.add_argument('--unload-at',type=float,default=55.)
    pose = cli.add_mutually_exclusive_group()
    pose.add_argument('--icp',action='store_true',default=True,help='默认使用真机 ICP 估计仿真点云')
    pose.add_argument('--ideal-pose',action='store_false',dest='icp',help='诊断用带延迟的真值参考')
    cli.add_argument('--motion-case',help='config.yaml 中指定的额外运动工况，自动启用运动')
    cli.add_argument('--rule',choices=('edge','central','halves'),help='图像无效区计数方法')
    for opt in ('raw','motion','frozen','isc'):
        cli.add_argument('--'+opt,action='store_true')
    args = cli.parse_args()
    cfg = setup(args.config)
    args.source = args.source or cfg['trusted']['source']
    if args.source=='trusted':
        from .trusted.source import directory
        from .common import load
        args.case = args.case or cfg['trusted']['case']
        if args.case not in load(directory(cfg)/'config.yaml')['cases']:
            cli.error('未配置该 TRUSTED 病例')
    elif args.case or args.fast:
        cli.error('病例选项只适用于 TRUSTED')
    if args.route is None:
        folder = 'trusted/plans' if args.source=='trusted' else 'renal'
        args.route = ROOT/'results'/folder/(args.kidney+'.npz')
    if args.rule:
        cfg['isc']['rule'] = args.rule
    if args.motion_case:
        if args.motion_case not in cfg['motion_cases']:
            cli.error('未知运动工况')
        args.motion = True
        cfg['control'].update(cfg['motion_cases'][args.motion_case])
    if args.chunk<1:
        cli.error('采集块长度必须为正')
    if not 0.05<=cfg['control']['speed_mm_s']<=.5:
        cli.error('扫查速度不在真机参数范围')
    if not 1<=args.lanes[0]<=args.lanes[1]<=cfg['path']['lanes']:
        cli.error('扫查线编号或顺序错误')
    for value in (args.length,args.seconds,args.unload_at):
        if value is not None and not (np.isfinite(value) and value>0):
            cli.error('时长和长度必须为有限正数')
    run(cfg,args)


if __name__=='__main__':
    main()
