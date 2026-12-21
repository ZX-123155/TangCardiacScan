"""切片、三次有理样条、最近点误差和局部法向。"""
import argparse
import numpy as np
from loguru import logger
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .common import ROOT, setup, save, simulator, transform, unit
from .pose import calibrate, roi_frame


def basis(t, count, degree, weights):
    knots = np.r_[np.zeros(degree), np.linspace(0,1,count-degree+1), np.ones(degree)]
    b = BSpline.design_matrix(t, knots, degree).toarray()*weights
    return b/b.sum(axis=1, keepdims=True)


def fit_slice(points, width, ordinate, frame, cfg):
    n = cfg['control_points']
    if len(points)<n:
        raise ValueError('切片点不足')
    a = basis(points[:,0]/width, n, cfg['degree'], np.ones(n))
    controls, _, rank, _ = np.linalg.lstsq(a,points[:,2],rcond=None)
    if rank != n:
        raise ValueError('切片缺失，控制点不可辨识')
    t = np.linspace(0,1,cfg['samples'])
    z = basis(t, n, cfg['degree'], np.ones(n)) @ controls
    dense = transform(frame, np.c_[width*t, np.full(len(t),ordinate), z])
    distances = cKDTree(dense).query(transform(frame,points))[0]
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(dense,axis=0),axis=1))]
    stations = np.linspace(0,arc[-1],int(np.ceil(arc[-1]/cfg['step_mm']))+1)
    curve = np.column_stack([np.interp(stations,arc,x) for x in dense.T])
    info = dict(n=len(points), mse_mm2=np.mean(distances**2),rmse_mm=np.sqrt(np.mean(distances**2)),
                max_mm=distances.max(),length_mm=arc[-1], controls_z_mm=controls)
    return curve,info


def estimate_normals(tree, xyz, viewpoint, k):
    patches = tree.data[tree.query(xyz,k=k)[1]]
    centered = patches-patches.mean(1,keepdims=True)
    _,v = np.linalg.eigh(centered.transpose(0,2,1) @ centered)
    z = v[:,:,0]
    z[np.sum(z*(viewpoint-xyz),axis=1)<0] *= -1
    return z


def frames(tangent, outward):
    # 论文 Z 向外，实际虚拟探头 +Z 入射。保持 +Y，X 和 Z 同时反向。
    x = unit(np.cross(tangent, -outward))
    return np.stack((x, np.cross(-outward,x),-outward),axis=2)


def angle_steps(r):
    return np.degrees(Rotation.from_matrix(r[:-1].transpose(0,2,1) @ r[1:]).magnitude())


def fit_lanes(p, roi, viewpoint, cfg):
    frame, w, h = roi
    uvw = transform(np.linalg.inv(frame),p)
    cloud = uvw[(uvw[:,0]>=0)&(uvw[:,0]<=w)&(uvw[:,1]>=0)&(uvw[:,1]<=h)]
    tree = cKDTree(p)
    lanes, stats = [], []
    for i,y in enumerate(np.linspace(0,h,cfg['lanes'])):
        sample = cloud[abs(cloud[:,1]-y)<=cfg['slice_mm']/2]
        xyz, row = fit_slice(sample,w,y,frame,cfg)
        out = estimate_normals(tree,xyz,viewpoint,cfg['neighbors'])
        raw = frames(np.gradient(xyz,axis=0),out)
        row.update(id=i+1, y_mm=y, max_rotation_deg=angle_steps(raw).max())
        stats.append(row)
        seq = slice(None,None,1 if i%2==0 else -1)
        lanes.append((xyz[seq],raw[seq]))
    return lanes,stats


def connect(lanes, cfg):
    from scipy.spatial.transform import Slerp
    points, mats, lane = [], [], []
    for index,(p,r) in enumerate(lanes):
        if index:
            length = np.linalg.norm(p[0]-points[-1][-1])
            t = np.linspace(0,1,int(np.ceil(length/cfg['step_mm']))+1)[1:-1]
            points.append(points[-1][-1]*(1-t[:,None])+t[:,None]*p[0])
            mats.append(Slerp([0,1],Rotation.from_matrix([mats[-1][-1],r[0]]))(t).as_matrix())
            lane.extend([0]*len(t))
        points.append(p)
        mats.append(r)
        lane.extend([index+1]*len(p))
    p,r = np.vstack(points), np.vstack(mats)
    sigma = cfg['smoothing_mm']/cfg['step_mm']
    smooth = gaussian_filter1d(r, sigma, axis=0,mode='nearest') if sigma else r
    return p, r, frames(smooth[:,:,1],unit(-smooth[:,:,2])), np.array(lane)


def plan(cfg,outdir):
    from .cloud import reconstruct
    sim = simulator(cfg)
    rng = np.random.default_rng(cfg['seed'])
    trial, camera = calibrate(cfg,sim,rng)
    roi = roi_frame(trial['points'],trial['pose'],cfg['path'])
    p, reg = reconstruct(sim,cfg['cloud'],rng,cfg['seed'])
    lanes,stats = fit_lanes(p,roi,trial['pose'][:3,3],cfg['path'])
    xyz,raw,cmd,ids = connect(lanes,cfg['path'])
    err = xyz[:,2]-1000*sim.abdomen(*(xyz[:,:2].T/1000))
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    info = dict(camera=camera,registration=reg,roi=roi,lanes=stats,length_mm=arc[-1],
                max_surface_error_mm=np.max(abs(err)),rms_surface_mm=np.sqrt(np.mean(err**2)),
                raw_step_deg=angle_steps(raw).max(),smoothed_step_deg=angle_steps(cmd).max())
    save(outdir/'geometry.json',info)
    with (outdir/'route.npz').open('wb') as file:
        np.savez_compressed(file, xyz=xyz, raw=raw, cmd=cmd, lane=ids, arc=arc,
                            paper_zyx_deg=Rotation.from_matrix(raw @ np.diag([-1,1,-1])).as_euler('ZYX',degrees=True))
    logger.info('相机 {}/{}，总长 {:.2f} mm，最大 RMSE {:.3f}，曲面最大偏差 {:.3f} mm',
                camera['success'],camera['trials'],arc[-1],max(s['rmse_mm'] for s in stats),abs(err).max())


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=type(ROOT),default=ROOT/'results')
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    plan(setup(),args.out)
