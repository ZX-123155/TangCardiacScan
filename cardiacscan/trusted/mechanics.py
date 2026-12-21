"""Renal3D89 有效深度接触模型与真机控制类之间的离线设备边界。"""
from functools import cached_property
from types import SimpleNamespace

import numpy as np

from ..common import load, simulator, transform
from ..plant import Phantom
from .source import ACOUSTIC, Rest, extension


def valid_contact(api):
    class ApproachContact(api.calibrated.ValidContact):
        """在校准下界以下保持端点系数，弹性解本身在无接触时趋于零。"""
        def material(self,sol):
            if 0 < sol['depth']*1000 < self.min_mm:
                return super().material(dict(sol,depth=self.min_mm*.001))
            return super().material(sol)
    return ApproachContact()


class Snapshot:
    """在 200 Hz 求解接触，按曝光时刻按需计算对应的位移。"""
    def __init__(self,solver,solution):
        self.solver = solver
        self.solution = solution

    @cached_property
    def u(self):
        if self.solution is None:
            return np.zeros_like(self.solver.grid)
        return self.solver.displacement(self.solution)

    def top(self):
        return self.u[:,:,-1]


class Surface(Rest):
    def __init__(self,tissue,limits):
        self.tissue = tissue
        self.solver = tissue.solver
        super().__init__(self.solver.grid)
        self.cfg = tissue.solid.cfg
        self.limits = limits
        self.state = Snapshot(self.solver,None)
        self.depth = self.force_n = 0.
        self.stats = dict(air=0,shallow=0,valid=0,relaxation_clipped=0,max_depth_mm=0.,
                          min_j=1.,max_j=1.,max_overlap_mm=0.,max_shift_mm=0.,max_inverse_mm=0.,
                          max_moment_nm=0.,field_checks=0)

    def contact(self,pose):
        pts = transform(pose,self.solver.geometry[0])
        top = self.surface(*pts[:,:2].T)
        if np.all(pts[:,2]>=top):
            self.stats['air'] += 1
            self.tissue.relaxed = self.tissue.last = None
            self.depth = self.force_n = 0.
            self.state = Snapshot(self.solver,None)
            return np.zeros(3),np.zeros(3)
        force,normal,moment = self.tissue.response(pose)
        sol = self.tissue.solution
        self.state = Snapshot(self.solver,sol)
        self.depth = sol['depth']
        self.force_n = float(force@normal)
        regime = 'shallow' if self.depth*1000 < self.solver.min_mm else 'valid'
        self.stats[regime] += 1
        self.stats['max_depth_mm'] = max(self.stats['max_depth_mm'],self.depth*1000)
        # 快速离开时原预压模型可能产生拉力。单边接触不传递拉力或切向力。
        if normal@sol['vector'] <= 0.:
            self.force_n = 0.
            self.stats['relaxation_clipped'] += 1
            return np.zeros(3),np.zeros(3)
        self.stats['max_moment_nm'] = max(self.stats['max_moment_nm'],float(np.linalg.norm(moment)))
        return force,moment

    def observe(self):
        warp = self.tissue.warp
        sol = self.state.solution
        if sol is None:
            if np.any(warp.u):
                warp.set_field(self.state.u)
            return 1.,0.
        u = self.state.u
        warp.set_field(u)
        pts = sol['points']
        overlap = float((warp.surface(pts[:,:2])-pts[:,2]).max()*1000)
        shift = float(np.linalg.norm(u[:,:,-1,:2],axis=-1).max()*1000)
        if overlap>self.limits['max_contact_error_mm'] or shift>self.limits['max_surface_shift_mm']:
            raise ValueError(f'FEM 表面偏差过大，重叠 {overlap:.3f} mm，切向形变 {shift:.3f} mm')
        s = self.stats
        s.update(min_j=min(s['min_j'],warp.min_j),max_j=max(s['max_j'],warp.max_j),
                 max_shift_mm=max(shift,s['max_shift_mm']),max_overlap_mm=max(overlap,s['max_overlap_mm']))
        s['field_checks'] += 1
        return warp.min_j,overlap


WRENCH_FIELDS = ('fx fy fz mx my mz fn depth_mm active relaxed_mm '
                 'sri_fx sri_fy sri_fz sri_mx sri_my sri_mz '
                 'tare_free_fx tare_free_fy tare_free_fz tare_free_mx tare_free_my tare_free_mz '
                 'r00 r01 r02 x r10 r11 r12 y r20 r21 r22 z').split()


def material_model(api,fast):
    if not fast:
        return api.tissue3d.Phantom
    from .accel import accelerated
    warp = accelerated(api)

    class FastMaterial(api.tissue3d.Phantom):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.warp = warp(self.solver.grid)
    return FastMaterial


class MovingFEM(Phantom):
    def __init__(self,cfg,dynamic,registration=None,*,fast=False):
        orig = simulator(cfg)
        settings = load(cfg['renal']/'config.yaml')
        simcfg = dict(settings,physics_hz=cfg['control']['force_hz'])
        rig = SimpleNamespace(sim=cfg['lmr']/'experiments/phantom_benchmark/simulation')
        with extension(cfg) as api:
            tissue = material_model(api,fast)(rig,simcfg,solver=valid_contact(api))
            surface = Surface(tissue,api.common.cfg['fem'])
        super().__init__(orig,cfg['control'],dynamic,registration,surface=surface)
        self.moment = np.zeros(3)
        self.log = None
        self.contact_pose = None
        self.origin[:] = surface.solver.mid+self.shift
        self.binding[:3,3] = self.origin
        self.sensor = tissue.sensor

    def local(self,probe,t):
        local = np.linalg.inv(self.motion(t)) @ probe @ ACOUSTIC
        local[:3,3] -= self.shift
        return local

    def reaction(self,probe,t,dt):
        if abs(dt-self.surface.tissue.dt)>1e-12:
            raise ValueError('接触步长与测力时钟不一致')
        pose = self.local(probe,t)
        self.contact_pose = pose
        force,moment = self.surface.contact(pose)
        rotation = self.motion(t)[:3,:3]
        self.moment = rotation@moment
        return rotation@force

    def measure(self,flange,tip,force):
        _,raw,wrench = self.sensor.sample(flange,tip,force)
        extra = self.sensor.rotation @ flange[:3,:3].T @ self.moment
        raw[3:] += extra
        wrench[3:] += extra
        if not np.isfinite(raw).all() or np.any(abs(raw)>self.sensor.ranges):
            raise ValueError('含接触力矩的六轴读数超出范围')
        if self.log:
            surface = self.surface
            sol = surface.state.solution
            state = [surface.force_n,surface.depth*1000,sol['active'] if sol else 0,
                     1000*(surface.tissue.relaxed or 0.)]
            data = np.concatenate((force,self.moment,state,raw,wrench,self.contact_pose[:3].ravel()))
            self.log.write(data.astype('<f8',copy=False).tobytes())
        return wrench
