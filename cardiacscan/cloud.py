"""带外参初值的双视角深度观测与刚性配准。"""
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from .common import transform


def capture(sim, cfg, rng, side):
    step = cfg['step']
    left,right,bottom,top = cfg.get('capture_mm',[-143,144,-90,176])
    u,v = np.meshgrid(np.arange(left,right,step), np.arange(bottom,top,step))
    xy = np.c_[u.ravel(),v.ravel()] + rng.uniform(-step/2,step/2,(u.size,2))
    xy = xy[side*xy[:,0] > -cfg.get('overlap_mm',112)]
    xy += sim.CENTER*1000
    surface = sim.surface if cfg.get('kidney') else sim.abdomen
    z = 1000*surface(*(xy.T/1000))
    points = np.c_[xy,z]
    eye = np.r_[sim.CENTER*1000 + [side*175, 45], 850.]
    rays = points-eye
    points += rays/np.linalg.norm(rays,axis=1)[:,None]*rng.normal(0,cfg['depth_noise'],(len(z),1))
    junk = rng.uniform([-140,-90,0],[140,170,350],(cfg['outliers'],3)) + np.r_[sim.CENTER*1000,0]
    return np.vstack([points, junk])


def preprocess(points, cfg):
    lo, hi = cfg['z_range']
    clipped = points[(points[:,2] > lo) & (points[:,2] < hi)]
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(clipped))
    pc = pc.voxel_down_sample(cfg['voxel'])
    pc,_ = pc.remove_statistical_outlier(nb_neighbors=16, std_ratio=1.5)
    labels = np.array(pc.cluster_dbscan(cfg['dbscan_radius'],cfg['min_neighbors']))
    if not np.any(labels >= 0):
        raise ValueError('DBSCAN 无有效簇')
    return pc.select_by_index(np.flatnonzero(labels == np.bincount(labels[labels>=0]).argmax()))


def features(pc, step):
    obj = pc.voxel_down_sample(step)
    params = o3d.geometry.KDTreeSearchParamHybrid
    obj.estimate_normals(params(radius=step*2.5, max_nn=40))
    obj.orient_normals_to_align_with_direction()
    feat = o3d.pipelines.registration.compute_fpfh_feature(obj, params(radius=step*5, max_nn=100))
    return obj,feat


def reconstruct(sim, cfg, rng, seed):
    o3d.utility.random.seed(seed)
    reg = o3d.pipelines.registration
    a,b = [preprocess(capture(sim,cfg,rng,s),cfg) for s in (-1,1)]
    perturb = np.eye(4)
    perturb[:3,:3] = Rotation.from_euler('xyz',[.18,-.22,.15],degrees=True).as_matrix()
    perturb[:3,3] = [1.,-.6,1.2]
    b.transform(perturb)
    step = cfg['coarse']
    src,fs = features(b,step)
    dst,fd = features(a,step)
    coarse = reg.registration_ransac_based_on_feature_matching(
        src,dst,fs,fd,True,step*1.5,reg.TransformationEstimationPointToPoint(),3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(.9),reg.CorrespondenceCheckerBasedOnDistance(1.5*step)],
        reg.RANSACConvergenceCriteria(30000,0.999))
    p = np.asarray(src.points)
    delta = np.linalg.norm(transform(coarse.transformation,p)-p,axis=1)
    accepted = coarse.fitness > .6 and np.median(delta) < cfg['registration_gate']
    initial = coarse.transformation if accepted else np.eye(4)
    a.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=6, max_nn=100))
    rough = reg.registration_icp(b,a,step,initial,reg.TransformationEstimationPointToPlane())
    fine = reg.registration_icp(b,a,cfg['icp_threshold'],rough.transformation,
                                reg.TransformationEstimationPointToPoint())
    if fine.fitness < .6:
        raise ValueError('配准重叠不足')
    correction = fine.transformation @ perturb
    info = dict(points=[len(a.points),len(b.points)], coarse_fitness=coarse.fitness,
                coarse_accepted=accepted, coarse_shift_mm=np.median(delta), icp_fitness=fine.fitness,
                inlier_rmse=fine.inlier_rmse, estimated=fine.transformation, injected=perturb,
                residual_mm=np.median(np.linalg.norm(transform(correction,p)-p,axis=1)))
    return np.vstack([np.asarray(a.points), transform(fine.transformation,np.asarray(b.points))]), info
