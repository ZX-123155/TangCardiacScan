"""将论文路径和受限的 ISC 姿态目标送入 lmr_ur5 真机控制类，禁止网络执行器。"""
from threading import Event
import numpy as np
from scipy.spatial.transform import Rotation

from .common import ROOT, load
from .plant import Clock, ForceSource, MemoryArm, Watch


def frozen_route(geometry, lane, length, mount, raw, shift):
    from tools.vision_recon.frozen_surface_scan import FrozenScanRoute, MAX_LENGTH_M
    with np.load(geometry, allow_pickle=False) as a:
        start = np.flatnonzero(a['lane']==lane[0])[0]
        stop = np.flatnonzero(a['lane']==lane[1])[-1]+1
        if length:
            stop = min(stop,np.searchsorted(a['arc'],a['arc'][start]+length)+1)
        part = slice(start,stop)
        p = a['xyz'][part]*.001 + shift
        r = a['raw' if raw else 'cmd'][part]
        arcs = (a['arc'][part]-a['arc'][start])*.001
    if len(p)<2 or arcs[-1] > MAX_LENGTH_M or np.any(np.diff(arcs)<=0):
        raise ValueError('路线长度或弧长序列无效，请分段')
    return FrozenScanRoute(np.full((len(p),2),-1),p,arcs,r,np.linalg.inv(mount),0.)


def solve_start(model,route,seed,offset):
    from tools.vision_recon.phantom_follow_kinematics import INITIAL_SOLVE_ITERATIONS
    target = route.target_at(0)
    flange = target.flange.copy()
    flange[:3,3] += target.probe[:3,1]*offset*.001
    for guess in model.seed_candidates(np.deg2rad(seed)):
        try:
            return model.solve(flange,guess,max_iterations=INITIAL_SOLVE_ITERATIONS*2,
                               position_tolerance_m=1e-6)
        except ValueError:
            continue
    raise ValueError('找不到保持探头滚转角的初始逆解')


def session_class():
    from tools.vision_recon.phantom_contact_follow import ContactServoSession
    from dataclasses import replace

    class ImageSession(ContactServoSession):
        # 只改变非原始的期望声束朝向。刚体参考点、法向、力投影和原始复核面保持不变。
        def _scan_target(self, current, arc, *, raw=False):
            target = super()._scan_target(current,arc,raw=raw)
            angle = self.watch.steering
            if raw or not angle:
                return target
            p = target.probe.copy()
            p[:3,:3] = p[:3,:3] @ Rotation.from_euler('x',angle,degrees=True).as_matrix()
            return replace(target,probe=p,flange=p @ self.inv_mount)

        def step(self, control, receiver, stop_event, *, authorization=None):
            if type(control) is not MemoryArm or receiver is not control:
                raise TypeError('只能使用内存设备')
            return super().step(control,receiver,stop_event,authorization=authorization)

    return ImageSession


def initialize(session,arm,scale):
    from tools.vision_recon.phantom_follow_control import preflight_follow_path, start_geometry_metrics
    current = session.watch.follow_preview_snapshot()[0]
    actual = arm.tcp @ session.mount
    session.set_alignment_reference(current,actual)
    aligned = session.target_observation(current)
    start_geometry_metrics(actual,aligned.target,session.cfg,current.frame.timestamp,contact=True)
    session.set_target(aligned)
    session.preflight_contact(arm,current)
    report = preflight_follow_path(
        session.watch,session.cfg,arm.model,arm,arm.q,arm.qd,aligned,session.goal,scale,'position',
        contact=True,probe_speed_limit_m_s=session.command_probe_speed_limit_m_s,
        probe_speed_limit_deg_s=session.probe_speed_limit_deg_s,
        check_alignment=lambda p: session.check_initial_alignment(p,current))
    session.generator.set_speed_scale(report['speed_scale'],alignment_ramp_scale=scale)


def build(cfg,body,clock,args):
    from tools.vision_recon import phantom_contact_follow as real
    from tools.vision_recon.contact_force_source import ContactForceReader
    from tools.vision_recon.phantom_follow_control import follow_settings
    from tools.vision_recon.phantom_follow_kinematics import CalibratedKinematics
    from tools.vision_recon.phantom_follow_otg import FollowOTG
    from tools.camera_calib.common import tcp_pose_to_matrix

    records = cfg['lmr']/'records'
    profile = load(records/'phantom_follow_profile_001.yaml')
    profile.update(calibrated_urdf=records/profile['calibrated_urdf'],
                   max_frame_age_s=real.CONTACT_MAX_FRAME_AGE_S,armed_fault_epoch=0)
    if args.frozen:
        profile['contact']['vision_after_contact'] = False
    limits = real.ContactLimits.from_profile(profile)
    if not args.frozen and not limits.uses_vision_after_contact(scan=True):
        raise ValueError('现场配置冻结连续扫查视觉，请核对 lmr_ur5 版本，禁止隐式覆盖')
    if getattr(args,'fixed_force',False):
        # 只在对照进程中选用真机控制类已有的固定力分支，不写回现场配置。
        from dataclasses import replace
        limits = replace(limits,adaptive_force_beta_per_m=None)
    vision = load(records/'vision_tracking.local.yaml')
    mount = tcp_pose_to_matrix(vision['flange_probe_pose6'])
    route = frozen_route(args.route,args.lanes,args.length,mount,args.raw,body.shift)
    watch = Watch(body,clock,route,mount,vision)
    watch.steering = 0.
    model = CalibratedKinematics(profile)
    q = solve_start(model,route,cfg['control']['seed_deg'],cfg['control']['initial_lateral_mm'])
    arm = MemoryArm(model,clock,q)
    src = ForceSource(body,clock,mount,arm.tcp)
    reader = ContactForceReader(src,flange_to_probe=mount,
                                flange_sri_origin_m=[0,0,body.sensor_reference])
    contact = real.ContactRuntime(limits,reader,Event())
    settings = follow_settings(watch,profile)
    scale = cfg['control']['scale']
    gen = FollowOTG(q,arm.qd,settings,scale,'position')
    session = session_class()(watch,settings,model,gen,q,arm.getTimestamp(),contact=contact,speed_scale=scale)
    initialize(session,arm,scale)
    session.start_periods()
    return session,arm,src
