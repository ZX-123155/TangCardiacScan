"""原图 5A 单张平面重投影压力测试。只计算像素、平面交点和误差，不生成新图片。"""
import argparse
from pathlib import Path

import cv2
import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation
import torch

from .common import ROOT, save, setup, transform
from .higher import Higher, infer, digest
from .pose import fit_camera


def projection(pose,camera):
    extrinsic = np.linalg.inv(pose)
    return camera @ extrinsic[:3,[0,1,3]]


def lift(uv,matrix):
    xy = np.c_[uv,np.ones(len(uv))] @ np.linalg.inv(matrix).T
    return np.c_[xy[:,:2]/xy[:,2:],np.zeros(len(xy))]


def trial(rgb,net,intrinsic,source,initial,truth,params,size,mask):
    pose = initial.copy()
    trajectory = []
    for _ in range(params['iterations']):
        m = projection(pose,intrinsic)
        pixels = cv2.warpPerspective(rgb,m @ np.linalg.inv(source),size)
        visible = cv2.warpPerspective(np.ones(rgb.shape[:2],'uint8'),m @ np.linalg.inv(source),
                                      size,flags=cv2.INTER_NEAREST)
        if not visible.any():
            return dict(converged=False,reason='empty',steps=trajectory)
        detected,peaks = infer(net,pixels,support=visible if mask else None)
        xyz = lift(detected,m)
        error = np.linalg.norm(xyz-truth,axis=1)
        validity = cv2.remap(visible,detected.astype('float32')[:,None,:],None,cv2.INTER_NEAREST)
        step = dict(peak=peaks,xyz=xyz,err_mm=error,inside=bool(validity.all()))
        trajectory.append(step)
        try:
            target = fit_camera(xyz,params['height'])
        except ValueError:
            return dict(converged=False,reason='order',steps=trajectory)
        step['jump_mm'] = np.linalg.norm(target[:3,3]-pose[:3,3])
        pose = target
        if step['jump_mm']<params['tolerance']:
            return dict(converged=True,steps=trajectory)
    return dict(converged=False,reason='iteration_limit',steps=trajectory)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--fig5',required=True,type=Path)
    cli.add_argument('--model',type=Path,default=ROOT/'local/higher.pth')
    cli.add_argument('--out',type=Path,default=ROOT/'results/perspective.json')
    cli.add_argument('--threads',type=int,default=3)
    cli.add_argument('--mask-support',action='store_true')
    cli.add_argument('--mm-per-pixel',type=float,default=.9)
    args = cli.parse_args()
    if digest(args.fig5)!='444da1f3d30099aae9b375993f18d1831305ca10cce5f94c7db85ec2447bfd2d':
        raise ValueError('不是核对过的论文图 5')
    cfg = setup()
    params = cfg['camera']
    rng = np.random.default_rng(cfg['seed'])
    torch.set_num_threads(args.threads)
    net = Higher(args.model)
    img = cv2.imdecode(np.fromfile(args.fig5,dtype=np.uint8),cv2.IMREAD_COLOR)[40:555,53:784,::-1]
    w,h = 768,640
    f = params['height']/args.mm_per_pixel
    k = np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
    s = 1/args.mm_per_pixel
    source = np.array([[s,0,img.shape[1]/2],[0,-s,img.shape[0]/2],[0,0,1.]])
    truth = lift((np.array([[1117,134],[1446,175],[1128,458],[1330,494]])-[912,40])*[731/730,1],source)
    rows = []
    for i in range(params['trials']):
        pose = np.eye(4)
        pose[:3,3] = rng.uniform(-1,1,3)*params['initial_shift']+[0.,0.,params['height']]
        rot = Rotation.from_euler('xyz',rng.uniform(-1,1,3)*params['initial_angle_deg'],degrees=True)
        pose[:3,:3] = np.diag([1.,-1.,-1.]) @ rot.as_matrix()
        rows.append(trial(img,net,k,source,pose,truth,params,(w,h),args.mask_support))
        logger.info('单图重投影 {} / {}，收敛 {}',i+1,params['trials'],rows[-1]['converged'])
    args.out.parent.mkdir(exist_ok=True,parents=True)
    save(args.out,dict(rows=rows,scale=args.mm_per_pixel,truth=truth,mask_support=args.mask_support))


if __name__=='__main__':
    main()
