"""仅提供虚拟时钟、传感器包、目标观测和只写内存的执行器。"""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from .common import transform


@dataclass
class Clock:
    start: float = 100.
    tick: int = 0

    def monotonic(self):
        return self.start + self.tick / 125

    @contextmanager
    def installed(self):
        from tools.vision_recon import contact_force_source, phantom_contact_follow
        from tools.vision_recon import phantom_follow_control, rtde_stream
        with ExitStack() as stack:
            for module in (contact_force_source, phantom_contact_follow, phantom_follow_control, rtde_stream):
                stack.enter_context(patch.object(module,'time',self))
            yield


class MemoryArm:
    """上一拍关节指令在当前拍精确到位，保留 FK 和关节差分。"""
    def __init__(self, model, clock, q):
        self.clock, self.model = clock, model
        self.q, self.qd = q.copy(), np.zeros(6)
        self.tcp = model.fk(q)
        self.sent = 0

    def isConnected(self):
        return True

    def isProgramRunning(self):
        return True

    def isEmergencyStopped(self):
        return False

    def isProtectiveStopped(self):
        return False

    def isJointsWithinSafetyLimits(self,q):
        self.model.check_q(q)
        return True

    def getRobotMode(self):
        return 7

    def getSpeedScaling(self):
        return 1.

    def getTimestamp(self):
        return self.clock.monotonic()

    def getActualQ(self):
        return self.q

    def getActualQd(self):
        return self.qd

    def getActualTCPPose(self):
        return np.r_[self.tcp[:3,3],Rotation.from_matrix(self.tcp[:3,:3]).as_rotvec()]

    def servoJ(self, q, v, a, dt, lookahead, gain):
        if dt != 1/125 or not np.all(np.isfinite(q)):
            raise ValueError('非法内存指令')
        self.qd = (np.asarray(q)-self.q)/dt
        self.q = np.asarray(q)
        self.tcp = self.model.fk(self.q)
        self.sent += 1
        return True


class Phantom:
    def __init__(self, sim, ctrl, dynamic, registration_mm=None, *, surface=None):
        self.cfg = ctrl
        self.dynamic = dynamic
        self.tracker = None
        self.surface = sim.SoftKidney(sim.CONFIG) if surface is None else surface
        self.sensor = sim.FlangeSensor()
        self.sensor_reference = sim.SRI['reference_z_m']
        self.shift = np.asarray(ctrl['phantom_shift_mm'])*.001
        self.origin = np.r_[sim.CENTER, self.surface.cfg['block_top_m']] + self.shift
        self.binding = np.eye(4)
        self.binding[:3,3] = self.origin
        self.plan_to_true = np.eye(4)
        if registration_mm is not None:
            err = np.array(registration_mm,dtype=float,copy=True)
            err[:3,3] *= .001
            offset = np.eye(4)
            offset[:3,3] = self.shift
            self.plan_to_true = offset @ np.linalg.inv(err) @ np.linalg.inv(offset)

    def measure(self,flange,tip,force):
        return self.sensor.sample(flange,tip,force)[2]

    def reference_truth(self,t):
        """仅用于评估。去除计划中注入的肩髋配准误差，再施加体模运动。"""
        return self.motion(t) @ self.plan_to_true

    def motion(self,t):
        pose = np.eye(4)
        if self.dynamic and t > self.cfg['start_motion_s']:
            phase = 2*np.pi*(t-self.cfg['start_motion_s'])/self.cfg['motion_period_s']
            vec = np.array(self.cfg['motion_mm'])*np.sin(phase*np.array([1,2,1]))*0.001
            yaw = self.cfg['motion_yaw_deg']*np.sin(phase)
            pose[:3,:3] = Rotation.from_euler('z',yaw,degrees=True).as_matrix()
            pose[:3,3] = self.origin+vec-pose[:3,:3]@self.origin
        return pose

    def reaction(self,probe,t,dt):
        motion = self.motion(t)
        local = motion[:3,:3].T @ (probe[:3,3]-motion[:3,3])
        return motion[:3,:3] @ self.surface.contact(local-self.shift,dt)


class ForceSource:
    def __init__(self, body, clock, mount, tcp):
        self.body, self.clock, self.mount = body, clock, mount
        self.hz = body.cfg['force_hz']
        self.previous = tcp.copy()
        self.index = 0
        self.packet = None

    def sample_until_now(self,tcp):
        last = self.clock.tick*self.hz//125
        for i in range(self.index+1,last+1):
            u = 1+(i/self.hz-self.clock.tick/125)*125
            pose = self.previous*(1-u) + u*tcp
            pose[:3,:3] = Rotation.from_matrix(pose[:3,:3]).as_matrix()
            probe = pose @ self.mount
            force = self.body.reaction(probe,i/self.hz,1/self.hz)
            if self.body.tracker:
                self.body.tracker.capture(i/self.hz,probe[:3,3])
            wrench = self.body.measure(pose,probe[:3,3],force)
            self.packet = (pose,self.body.sensor.rotation.T @ wrench[:3],
                           self.body.sensor.rotation.T @ wrench[3:])
        self.previous = tcp.copy()
        self.index = last

    def get(self,include_timing):
        pose,f,m = self.packet
        stamp = self.clock.start+self.index/self.hz
        now = self.clock.monotonic()
        timing = dict(force_source_unix_s=stamp, pose_source_unix_s=stamp, ros_read_unix_s=now,
                      read_monotonic_s=now, compensated_torque_at_sri_tool0_nm=m.tolist())
        state = np.r_[pose[:3,3],Rotation.from_matrix(pose[:3,:3]).as_quat()]
        return f,self.index%65536,now-stamp,self.index,stamp,None,state,timing


@dataclass
class Observation:
    frame: object
    target: object
    model_pose: np.ndarray
    rigid_probe: np.ndarray
    registration: dict
    normal_dropout: object = None
    visual_dropout: object = None
    stable: bool = True


class Watch:
    def __init__(self, body, clock, scan, mount, config):
        self.body, self.clock = body,clock
        self.scan_route,self.flange_to_probe = scan,mount
        self.template = SimpleNamespace(initial_pose=body.binding)
        self.config = dict(config,scan_two_points=True,scan_allow_motion=True,method='depth',
                           scan_speed_m_s=body.cfg['speed_mm_s']/1000,follow_mode='contact')
        self.previous = None
        self.obs = None

    def is_read_only_overlay(self):
        return False

    def follow_preview_snapshot(self):
        cfg = self.body.cfg
        t = self.clock.tick/125-cfg['latency_ms']/1000
        t = np.floor(t*cfg['depth_hz']+1e-9)/cfg['depth_hz']
        if t != self.previous:
            self.previous = t
            if self.body.tracker:
                motion,info = self.body.tracker.estimate(t)
            else:
                motion,info = self.body.motion(t),dict(registration_backend='delayed_simulated_rigid_pose')
            target = self.scan_route.target_at(0,transform=motion)
            frame = SimpleNamespace(timestamp=self.clock.start+t,stationary=False)
            self.obs = Observation(frame,target,motion @ self.body.binding,target.probe,
                                   info)
        return self.obs,None,0
