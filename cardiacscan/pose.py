"""图 5、图 6F 的相机矫正与投影。单位 mm。"""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .common import load, transform, unit


def fit_camera(points, height):
    if points.shape != (4, 3) or not np.isfinite(points).all():
        raise ValueError('需要四个有效三维点')
    center = points.mean(axis=0)
    _, s, vt = np.linalg.svd(points-center)
    if s[1] < 1e-6:
        raise ValueError('肩髋共线')
    z = vt[-1] * (-1 if vt[-1, 2] > 0 else 1)
    y = unit(np.cross(z, points[1]-points[0]))
    if y @ (points[2:].mean(axis=0)-center) <= 0:
        raise ValueError('关键点左右或头足顺序错误')
    t = np.eye(4)
    t[:3,:3] = np.stack((np.cross(y, z), y, z), axis=1)
    t[:3,3] = center-height*z
    return t


def observe(points, pose, camera, rng, cfg):
    k = np.asarray(camera['camera_matrix'])
    d = np.asarray(camera['distortion_coefficients'])
    local = transform(np.linalg.inv(pose), points)
    uv = cv2.projectPoints(local, np.zeros(3), np.zeros(3), k, d)[0]
    uv += rng.normal(0, cfg['pixel_noise'], uv.shape)
    rays = cv2.undistortPoints(uv, k, d).reshape(-1, 2)
    depth = local[:,2] + rng.normal(0, cfg['depth_noise'], len(local))
    valid = np.all((uv >= 0) & (uv < [camera['image_width'], camera['image_height']]))
    return transform(pose, np.c_[rays, np.ones(len(rays))]*depth[:,None]), bool(valid)


def calibrate(cfg, sim, rng):
    camera = load(cfg['lmr']/'experiments/phantom_benchmark/simulation/model/camera.json')
    c = cfg['camera']
    xy = np.array(c['landmarks']) + sim.CENTER*1000
    truth = np.c_[xy, 1000*sim.abdomen(*(xy.T/1000))]
    optimal = fit_camera(truth, c['height'])
    rows = []
    for _ in range(c['trials']):
        pose = optimal.copy()
        pose[:3,3] += rng.uniform(-1, 1, 3)*c['initial_shift']
        rot = Rotation.from_euler('xyz', rng.uniform(-1,1,3)*c['initial_angle_deg'], degrees=True)
        pose[:3,:3] = pose[:3,:3] @ rot.as_matrix()
        initial = pose.copy()
        for i in range(c['iterations']):
            points, visible = observe(truth, pose, camera, rng, c)
            if not visible:
                break
            new = fit_camera(points, c['height'])
            jump = np.linalg.norm(new[:3,3] - pose[:3,3])
            pose = new
            if jump < c['tolerance']:
                break
        err = Rotation.from_matrix(optimal[:3,:3].T @ pose[:3,:3]).magnitude()
        rows.append(dict(initial=initial, iterations=i+1, converged=visible and jump < c['tolerance'],
                         visible=visible, points=points, pose=pose, angle_deg=np.degrees(err),
                         initial_mm=np.linalg.norm(initial[:3,3]-optimal[:3,3]),
                         error_mm=np.linalg.norm(pose[:3,3]-optimal[:3,3])))
    kept = [r for r in rows if r['converged']]
    if not kept:
        raise ValueError('无有效相机矫正')
    a = np.stack([r['points'] for r in kept])
    return kept[0], dict(success=len(kept), trials=len(rows), truth=truth, optimal=optimal,
                         max_deviation_mm=np.linalg.norm(a-a.mean(0),axis=2).max(0),
                         mean_error_mm=np.mean([r['error_mm'] for r in kept]), rows=rows)


def roi_frame(points, pose, cfg):
    a,b,c,d = transform(np.linalg.inv(pose), points)[:,:2]
    x = unit(b-a)
    y = np.array([-x[1],x[0]])
    if y @ (c+d-a-b) <= 0:
        raise ValueError('ROI 头足方向无效')
    start, height, width = np.linalg.norm(b-a)*np.array(cfg['proportions'])
    g1 = (a+b)/2 + start*y
    frame = np.eye(4)
    frame[:2,0], frame[:2,1], frame[:2,3] = x, y, g1
    frame[1,0] += np.tan(np.deg2rad(cfg['theta_deg']))*y[1]
    frame[0,0] += np.tan(np.deg2rad(cfg['theta_deg']))*y[0]
    return pose @ frame, width, height
