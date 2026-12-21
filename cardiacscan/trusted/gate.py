"""离线复演首次运动确认。并行观察同一曝光、噪声和探头掩蔽下去掉局部形变的点云。"""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from loguru import logger
import numpy as np

from ..common import ROOT,load,save,setup
from ..live import build
from ..loop import Imaging,drive,source_hashes
from ..plant import Clock
from ..tracker import SurfaceTracker
from .mechanics import MovingFEM
from .source import sha


class RigidTracker(SurfaceTracker):
    def capture(self,t,tip):
        # 保留相同接触状态和接触点排除区域。仅抹掉仿体点在材料坐标下的位移。
        state = self.body.surface.state
        frame = SimpleNamespace(solution=state.solution,top=lambda:np.zeros_like(self.body.surface.grid[:,:,-1]))
        self.history.append((t,tip.copy(),frame))


class PairedTracker:
    def __init__(self,body,settings):
        self.live = SurfaceTracker(body,settings)
        self.rigid = RigidTracker(body,settings)
        self.reference = None

    def capture(self,t,tip):
        for tracker in (self.live,self.rigid):
            tracker.capture(t,tip)

    def estimate(self,t):
        self.reference,_ = self.rigid.estimate(t)
        return self.live.estimate(t)


def projection(monitor,pose):
    shift,angle = monitor.delta(monitor.binding,pose)
    return dict(shift_mm=1000*shift,angle_deg=angle)


def measured(monitor):
    row = projection(monitor,monitor.samples[-1][1])
    if monitor.confirmation_station is not None or abs(row['shift_mm']-monitor.confirmation_shift_m*1000)>1e-9:
        raise ValueError('本核验要求以整条扫查路线作运动确认')
    return dict(row,frames=monitor.motion_frames,compensating=monitor.compensating)


class Evidence:
    """作为 drive 的 CSV 行接收器。绝不向控制器写入旁路估计。"""
    def __init__(self,session,body,clock,reader):
        from tools.vision_recon.phantom_contact_follow import ScanMotionMonitor
        self.session,self.body,self.clock,self.reader = session,body,clock,reader
        self.live = session.scan_pose_monitor
        self.shadow = ScanMotionMonitor(self.live.settings,self.live.window_s,session.scan_route,self.live.binding)
        self.exposures = []
        self.stamp = None
        self.error = 0.

    def writerow(self,row):
        ref = next(self.reader)
        if ref[1]!=row[1]:
            raise ValueError(f'第 {row[0]} 拍阶段不符')
        a = np.array([float(x) for x in ref[:1]+ref[2:]])
        b = np.array(row[:1]+row[2:],dtype=float)
        error = np.max(abs(a-b))
        if not np.isfinite(error) or error>1e-9:
            raise ValueError(f'第 {row[0]} 拍与全程轨迹偏差 {error}')
        self.error = max(error,self.error)
        stamp = self.live.control_stamp
        if stamp is None or stamp==self.stamp:
            return
        self.stamp = stamp
        obs = self.session.watch.obs
        if obs.frame.timestamp!=stamp:
            raise ValueError('观测时间和控制接受时间不一致')
        rigid = self.body.tracker.reference @ self.body.binding
        reason = self.shadow.reason(replace(obs,model_pose=rigid))
        if reason:
            raise ValueError(reason)
        self.shadow.update_control_pose()
        exposure = stamp-self.clock.start
        start = self.body.cfg['start_motion_s']
        truth = self.body.motion(exposure) @ self.body.binding
        self.exposures.append(dict(tick=row[0],time_s=row[0]/125-start,exposure_s=exposure-start,
                                   truth=projection(self.live,truth),raw=projection(self.live,obs.model_pose),
                                   filtered=measured(self.live),rigid=measured(self.shadow)))


def first(rows,key,threshold,rotation,n):
    idx = next((i for i,r in enumerate(rows) if r[key]['compensating']),None)
    if idx is None or idx<n-1:
        raise ValueError('复演窗口内没有足够的确认曝光')
    window = rows[idx-n+1:idx+1]
    if len(window)!=n or not all(r[key]['shift_mm']>threshold or r[key]['angle_deg']>rotation for r in window):
        raise ValueError('连续超阈值证据不足')
    if [r[key]['frames'] for r in window]!=list(range(1,n+1)) or np.any(np.diff([r['exposure_s'] for r in window])<=0):
        raise ValueError('确认计数或曝光时序不符')
    return window


def summary(rows):
    from tools.vision_recon.phantom_contact_follow import (
        SCAN_STATIC_DEADBAND_M,SCAN_STATIC_DEADBAND_DEG,SCAN_MOTION_CONFIRM_FRAMES)
    threshold,angle,n = SCAN_STATIC_DEADBAND_M*1000,SCAN_STATIC_DEADBAND_DEG,SCAN_MOTION_CONFIRM_FRAMES
    data = dict(translation_mm=threshold,rotation_deg=angle,confirmation_frames=n,exposures=len(rows))
    for key in ('filtered','rigid'):
        data[key] = first(rows,key,threshold,angle,n)
    for key in ('truth','raw','filtered','rigid'):
        data[key+'_first_exposure_s'] = next((r['exposure_s'] for r in rows
            if r[key]['shift_mm']>threshold or r[key]['angle_deg']>angle),None)
    return data


def replay(folder,cfg,plans,duration):
    meta = load(folder/'summary.json')
    opt = meta['options']
    if opt.get('motion_case'):
        ctrl = dict(cfg['control'],**cfg['motion_cases'][opt['motion_case']])
        cfg = dict(cfg,control=ctrl)
    path = plans/(opt['kidney']+'.npz')
    if (source_hashes(cfg)!=meta['sources'] or meta['config']!=cfg['control'] or not opt['motion']
            or not opt['icp'] or opt['frozen'] or meta['registration_injected'] or sha(path)!=meta['route_sha256']):
        raise ValueError('现场来源、轨迹或运动参数不符')
    opts = dict(opt,route=path,capture=False,seconds=cfg['control']['start_motion_s']+duration)
    args = SimpleNamespace(**opts)
    clock = Clock()
    body = MovingFEM(cfg,True,fast=args.fast)
    body.tracker = PairedTracker(body,cfg['tracker'])
    images = Imaging(cfg,args,body)
    with (folder/'servo.csv').open(encoding='utf8',newline='') as f,clock.installed():
        ref = csv.reader(f)
        next(ref)
        session,arm,src = build(cfg,body,clock,args)
        log = Evidence(session,body,clock,ref)
        drive(cfg,args,session,arm,src,images,clock,log,{},None)
    result = summary(log.exposures)
    result.update(ticks=clock.tick,max_servo_error=log.error,source_sha=sha(folder/'servo.csv'))
    save(folder/'gate_check.json',result)
    logger.info('{} 复演 {} 拍，仿真控制器首次补偿 {:.3f} s，刚体点云旁路 {:.3f} s',
                folder.name,clock.tick,result['filtered'][-1]['time_s'],result['rigid'][-1]['time_s'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('runs',nargs='+',type=Path)
    cli.add_argument('--plans',type=Path,default=ROOT/'results/trusted/plans')
    cli.add_argument('--duration',type=float,default=8.,help='模拟运动开始后继续复算的秒数')
    args = cli.parse_args()
    if not np.isfinite(args.duration) or args.duration<=0.:
        cli.error('诊断时长应为有限正数')
    cfg = setup()
    for folder in args.runs:
        replay(folder,cfg,args.plans,args.duration)
