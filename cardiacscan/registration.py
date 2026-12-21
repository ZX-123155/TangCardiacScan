"""已知仿体固定安装关系下，将肩髋测量误差传播到整条肾脏路径。"""
import argparse
from pathlib import Path

from loguru import logger
import numpy as np
from scipy.spatial.transform import Rotation

from .common import ROOT, load, save, setup, simulator, transform
from .pose import fit_camera, observe


def rigid_fit(template, observed):
    a,b = np.asarray(template),np.asarray(observed)
    if a.shape!=(4,3) or b.shape!=a.shape or not np.isfinite([a,b]).all():
        raise ValueError('需四个对应三维点')
    x,y = a.mean(0),b.mean(0)
    u,s,vt = np.linalg.svd((a-x).T @ (b-y))
    if s[1]<1e-8:
        raise ValueError('关键点共线')
    r = vt.T @ np.diag([1.,1.,np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    t = np.eye(4)
    t[:3,:3] = r
    t[:3,3] = y-r @ x
    return t


def placement(landmarks,c,rng):
    o = landmarks.mean(0)
    angles = rng.uniform(-1,1,3)*c['rotation_deg']
    t = np.eye(4)
    t[:3,:3] = Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
    t[:3,3] = o+rng.uniform(-1,1,3)*c['translation_mm']-t[:3,:3] @ o
    return t


def align(landmarks,calibration,camera,rng,settings):
    pose = camera.copy()
    for i in range(settings['iterations']):
        observed,visible = observe(landmarks,pose,calibration,rng,settings)
        if not visible:
            return None,'fov',i+1
        update = fit_camera(observed,settings['height'])
        if np.linalg.norm(update[:3,3]-pose[:3,3]) < settings['tolerance']:
            return observed,'ok',i+1
        pose = update
    return None,'limit',settings['iterations']


def trials(cfg,points):
    sim = simulator(cfg)
    c = cfg['registration']
    rng = np.random.default_rng(c['seed'])
    calibration = load(cfg['lmr']/'experiments/phantom_benchmark/simulation/model/camera.json')
    xy = np.array(cfg['camera']['landmarks'])+sim.CENTER*1000
    template = np.c_[xy,1000*sim.abdomen(*(xy.T/1000))]
    sensor = fit_camera(template,cfg['camera']['height'])
    results = []
    for i in range(c['trials']):
        truth = placement(template,c,rng)
        match,status,n = align(transform(truth,template),calibration,sensor,rng,cfg['camera'])
        row = dict(trial=i,truth=truth,status=status,iterations=n)
        if match is not None:
            residual = np.linalg.inv(truth) @ rigid_fit(template,match)
            before = np.linalg.norm(transform(truth,points)-points,axis=1)
            after = np.linalg.norm(transform(residual,points)-points,axis=1)
            degrees = Rotation.from_matrix(residual[:3,:3]).magnitude()*180/np.pi
            row.update(residual=residual,angle_deg=degrees,uncorrected_rms_mm=np.sqrt(np.mean(before**2)),
                       corrected_rms_mm=np.sqrt(np.mean(after**2)),peak_mm=after.max())
        results.append(row)
    return results


def apply_residual(path,output,residual):
    # 固定肾脏与肩髋的安装变换。真值只用于把带配准误差的路线写回仿体坐标系。
    with np.load(path,allow_pickle=False) as f:
        data = {k:f[k] for k in f.files}
    data['xyz'] = transform(residual,data['xyz'])
    for k in ('cmd','raw'):
        data[k] = residual[:3,:3] @ data[k]
    data['registration_residual_mm'] = residual
    with output.open('wb') as f:
        np.savez_compressed(f,**data)


def run(cfg,folder):
    points = []
    paths = [folder/(t+'.npz') for t in ('long','transverse')]
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            points.append(f['xyz'])
    rows = trials(cfg,np.vstack(points))
    ok = [row for row in rows if row['status']=='ok']
    if not ok:
        raise ValueError('无有效配准')
    worst = max(ok,key=lambda r:r['peak_mm'])
    result = dict(success=len(ok),trials=len(rows),worst=worst,rows=rows)
    for key in ('uncorrected_rms_mm','corrected_rms_mm','peak_mm','angle_deg'):
        result[key] = np.percentile([r[key] for r in ok],[50,95,100])
    save(folder/'registration.json',result)
    for path in paths:
        apply_residual(path,path.with_name(path.stem+'_stress.npz'),worst['residual'])
    logger.info('肩髋合成观测 {} / {}，两组路线校正前后 RMS 中位数 {:.3f} → {:.3f} mm，峰值 {:.3f} mm',
                len(ok),len(rows),result['uncorrected_rms_mm'][0],result['corrected_rms_mm'][0],worst['peak_mm'])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--dir',type=Path,default=ROOT/'results/renal')
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    args = cli.parse_args()
    run(setup(args.config),args.dir)
