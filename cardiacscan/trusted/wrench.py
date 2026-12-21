"""独立核验 200 Hz 传感器的力臂、重力、接触力矩以及互补解。"""
import argparse
from pathlib import Path

from loguru import logger
import numpy as np
from scipy.spatial.transform import Rotation

from ..common import load,setup,save,simulator
from ..evaluate import table
from .mechanics import WRENCH_FIELDS
from .source import ACOUSTIC,extension,sha


def samples(folder,report):
    if report['wrench_fields']!=WRENCH_FIELDS:
        raise ValueError('六轴数据列名不一致')
    data = np.memmap(folder/'contact.f64',mode='r',dtype='<f8')
    if data.size!=report['force_samples']*len(WRENCH_FIELDS) or not np.isfinite(data).all():
        raise ValueError('力包数量不符或非有限')
    return data.reshape(-1,len(WRENCH_FIELDS))


def rotations(ctrl,opt,n):
    t = np.arange(1,n+1)/ctrl['force_hz']
    phase = 2*np.pi*np.maximum(t-ctrl['start_motion_s'],0)/ctrl['motion_period_s']
    yaw = ctrl['motion_yaw_deg']*np.sin(phase)*int(opt['motion'])
    return Rotation.from_euler('z',yaw,degrees=True).as_matrix()


def project(matrices,vectors):
    return (matrices@np.broadcast_to(vectors,(len(matrices),3))[...,None])[...,0]


def verify_wrench(data,world,sim,mount):
    sensor = sim.FlangeSensor()
    acoustic = data[:,22:].reshape(-1,3,4)
    r = world@acoustic[:,:,:3]@ACOUSTIC[:3,:3].T@mount[:3,:3].T
    base_to_ft = sensor.rotation @ r.transpose(0,2,1)
    f,m = project(base_to_ft,data[:,:3]),project(base_to_ft,data[:,3:6])
    lever = sensor.rotation@(mount[:3,3]-[0,0,sim.SRI['reference_z_m']])
    calibrated = np.c_[f,np.cross(lever,f)+m]
    weight = project(base_to_ft,sensor.weight)
    raw = calibrated+sensor.bias+np.c_[weight,np.cross(sensor.com,weight)]
    error = np.maximum(abs(raw-data[:,10:16]),abs(calibrated-data[:,16:22])).max(axis=0)
    if error.max()>1e-8 or np.any(abs(raw)>sensor.ranges):
        raise ValueError(f'原始与补偿六轴复算不符 {error}')
    if np.any(data[:,6]<0) or np.any(data[data[:,7]==0,:7]):
        raise ValueError('出现拉力或空气中有接触力')
    return dict(samples=len(data),max_reconstruction_error=error,peak_abs_raw=abs(raw).max(axis=0),
                peak_abs_compensated=abs(calibrated).max(axis=0),max_moment_nm=np.linalg.norm(m,axis=1).max(),
                zero_depth=int((data[:,7]==0).sum()),peak_depth_mm=data[:,7].max())


def independent_load(data,rotation,solver,params):
    pose = np.eye(4)
    pose[:3] = data[22:].reshape(3,4)
    sol = solver.solve(pose)
    depth = sol['depth']*1000
    material = solver.material(dict(sol,depth=max(solver.min_mm,depth)*.001))
    relaxed = data[9]
    load = material*np.linalg.norm(sol['vector'])*max(0.,1+params['relaxation_fraction']*(1-relaxed/depth))
    normal = rotation@sol['vector']/np.linalg.norm(sol['vector'])
    errors = [abs(load-data[6]),abs(load-data[:3]@normal),abs(depth-data[7]),abs(sol['active']-data[8])]
    if max(errors)>1e-6 or not np.isfinite(errors).all():
        raise ValueError(f'力学重算不一致 {errors}')
    return sol,errors


def force_check(data,world,solver,settings,hz,stride):
    idx = np.flatnonzero(data[:,7]>0.)
    targets = np.unique(np.r_[idx[::stride],idx[[0,-1]],data[:,7].argmax(),data[:,6].argmax()])
    errors = [independent_load(data[i],world[i],solver,settings)[1] for i in targets]
    memory = data[idx,9]
    prev = np.where(np.diff(idx)==1,memory[:-1],data[idx[1:],7])
    decay = np.exp(-1/(hz*settings['relaxation_time_s']))
    expected = prev*decay+(1.-decay)*data[idx[1:],7]
    np.testing.assert_allclose(memory[0],data[idx[0],7],atol=1e-12)
    np.testing.assert_allclose(expected,memory[1:],atol=1e-12,rtol=0)
    return dict(replayed=len(targets),stride_samples=stride,errors=np.max(errors,axis=0),
                relaxation_max_error_mm=np.max(abs(expected-memory[1:])))


def inspect(cfg,folder,stride):
    from renal_sim.rig import Rig
    from renal_sim.io import config
    info = load(folder/'summary.json')
    data = samples(folder,info)
    ctrl,opt = info['config'],info['options']
    world = rotations(ctrl,opt,len(data))
    sim = simulator(cfg)
    checks = verify_wrench(data,world,sim,Rig(cfg['lmr'],config()).mount)
    with extension(cfg) as api:
        solver = api.calibrated.ValidContact()
        f = api.common.cfg['fem']
    expected = info['mechanics']
    shallow = int(((data[:,7]>0)&(data[:,7]<solver.min_mm)).sum())
    if (checks['zero_depth']!=expected['air'] or shallow!=expected['shallow'] or
            len(data)-checks['zero_depth']-shallow!=expected['valid'] or data[:,7].max()>solver.max_mm):
        raise ValueError('接触深度区间或数量不符')
    servo = table(folder/'servo.csv')
    ids = servo['tick'].astype(int)*ctrl['force_hz']//125
    start = servo['rtde_s'][0]-1/125
    np.testing.assert_allclose(servo['force_source_s'],start+ids/ctrl['force_hz'],rtol=0,atol=1e-9)
    follow = servo['stage']==1
    phase = data[ids[follow]-1]
    checks.update(force_check(data,world,solver,f,ctrl['force_hz'],stride))
    checks.update(source_sha=sha(folder/'contact.f64'),shallow=shallow,valid=expected['valid'],
                  follow_depth_mm=[phase[:,7].min(),phase[:,7].max()],
                  follow_below_range=int((phase[:,7]<solver.min_mm).sum()))
    return checks


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('runs',nargs='+',type=Path)
    cli.add_argument('--stride',type=int,default=200)
    args = cli.parse_args()
    if args.stride<1:
        cli.error('步长必须为正数')
    cfg = setup()
    for folder in args.runs:
        audit = inspect(cfg,folder,args.stride)
        save(folder/'wrench_check.json',audit)
        logger.info('{} 复算 {} 个六轴包，抽查 {} 组接触，最大六轴误差 {:.3g}，跟随压入区间 {} mm',
                    folder.name,audit['samples'],audit['replayed'],max(audit['max_reconstruction_error']),
                    audit['follow_depth_mm'])
