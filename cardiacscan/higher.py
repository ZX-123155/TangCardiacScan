"""COCO HigherHRNet-W32 单人体推理。使用 OpenMMLab 发布的张量，按键校验网络结构。"""
import argparse
from pathlib import Path

import cv2
from loguru import logger
import numpy as np
import torch
from torch.nn import functional as F

from .common import ROOT, save
from .weights import digest, fetch

URL = 'https://download.openmmlab.com/mmpose/bottom_up/higher_hrnet32_coco_512x512-8ae85183_20200713.pth'
SHA = '8ae85183fb0c970736e8b0c95cfe60d3399e9bc39b7b21548107d9c1acc5c52c'


class Higher:
    def __init__(self,path):
        if digest(path) != SHA:
            raise ValueError('非预期的模型摘要')
        self.w = torch.load(path,map_location='cpu',weights_only=True)['state_dict']
        self.used = set()

    def tensor(self,k):
        self.used.add(k)
        return self.w[k]

    def norm(self,x,k):
        values = [self.tensor(k+'.'+name) for name in ('running_mean','running_var','weight','bias')]
        return F.batch_norm(x,*values,training=False)

    def layer(self,x,conv,bn,stride=1):
        w = self.tensor(conv+'.weight')
        return self.norm(F.conv2d(x,w,stride=stride,padding=w.shape[-1]//2),bn)

    def pair(self,x,k,stride=1):
        return self.layer(x,k+'.0',k+'.1',stride)

    def block(self,x,k,n=2):
        z = x
        for i in range(1,n+1):
            z = self.layer(z,f'{k}.conv{i}',f'{k}.bn{i}')
            if i<n:
                z = F.relu(z)
        if k+'.downsample.0.weight' in self.w:
            x = self.pair(x,k+'.downsample')
        return F.relu(z+x)

    def fusion(self,features,k,i):
        total = None
        for j,x in enumerate(features):
            name = f'{k}.fuse_layers.{i}.{j}'
            if j>i:
                x = F.interpolate(self.pair(x,name),scale_factor=2**(j-i),mode='nearest')
            elif j<i:
                for step in range(i-j):
                    x = self.pair(x,f'{name}.{step}',2)
                    if step+1<i-j:
                        x = F.relu(x)
            total = x if total is None else total+x
        return F.relu(total)

    def backbone(self,x):
        for i in (1,2):
            x = F.relu(self.layer(x,f'backbone.conv{i}',f'backbone.bn{i}',2))
        for j in range(4):
            x = self.block(x,f'backbone.layer1.{j}',3)
        xs = [F.relu(self.pair(x,'backbone.transition1.0')),
              F.relu(self.pair(x,'backbone.transition1.1.0',2))]
        for stage,count in [(2,1),(3,4),(4,3)]:
            if stage>2:
                xs.append(F.relu(self.pair(xs[-1],f'backbone.transition{stage-1}.{stage-1}.0',2)))
            for m in range(count):
                k = f'backbone.stage{stage}.{m}'
                for j in range(stage):
                    for b in range(4):
                        xs[j] = self.block(xs[j],f'{k}.branches.{j}.{b}')
                n = 1 if stage==4 and m==count-1 else stage
                xs = [self.fusion(xs,k,i) for i in range(n)]
        return xs[0]

    @torch.inference_mode()
    def heatmaps(self,x):
        x = self.backbone(x)
        key = 'keypoint_head.final_layers.'
        low = F.conv2d(x,self.tensor(key+'0.weight'),self.tensor(key+'0.bias'))
        k = 'keypoint_head.deconv_layers.0'
        z = torch.cat([x,low],dim=1)
        z = F.conv_transpose2d(z,self.tensor(k+'.0.0.weight'),stride=2,padding=1)
        z = F.relu(self.norm(z,k+'.0.1'))
        for i in range(1,5):
            z = self.block(z,f'{k}.{i}.0')
        high = F.conv2d(z,self.tensor(key+'1.weight'),self.tensor(key+'1.bias'))
        unused = [s for s in set(self.w)-self.used if not s.endswith('num_batches_tracked')]
        if unused:
            raise ValueError(f'未覆盖的模型参数 {unused[:3]}')
        h = (high+F.interpolate(low[:,:17],scale_factor=2,mode='bilinear',align_corners=False))/2
        return (h[0,[6,5,12,11]]+h[1,[5,6,11,12]].flip(-1))/2


def mask_heatmaps(heat, support, scale, offset):
    # 半分辨率热图的坐标回投到 RGB 图像。只接受有深度支持的像素。
    yy,xx = np.indices(heat.shape[1:])
    xy = np.stack([xx,yy],axis=-1)
    uv = ((xy+.5)*2-offset)/scale
    visible = cv2.remap(support.astype('uint8'),uv.astype('float32'),None,cv2.INTER_NEAREST)
    if not visible.any():
        raise ValueError('重投影画面没有可见区域')
    return np.where(visible[None,:,:]>0,heat,-np.inf)


def infer(net,rgb,short=512,support=None):
    h,w = rgb.shape[:2]
    scale = short/min(h,w)
    size = np.ceil(np.array([w,h])*scale/64).astype(int)*64
    offset = (size-[w*scale,h*scale])/2
    padded = cv2.warpAffine(rgb,np.c_[np.eye(2)*scale,offset],tuple(size))
    x = torch.tensor(padded,dtype=torch.float32)/255.
    x = (x-torch.tensor([.485,.456,.406]))/torch.tensor([.229,.224,.225])
    x = x.permute(2,0,1)
    heat = net.heatmaps(torch.stack([x,x.flip(-1)])).numpy()
    if support is not None:
        heat = mask_heatmaps(heat,support,scale,offset)
    pts,scores = [],[]
    for channel in heat:
        j,i = np.unravel_index(channel.argmax(),channel.shape)
        pos = np.array([i,j],float)
        if 0<i<channel.shape[1]-1 and 0<j<channel.shape[0]-1 and np.isfinite(channel[j-1:j+2,i-1:i+2]).all():
            pos += .25*np.sign([channel[j,i+1]-channel[j,i-1],channel[j+1,i]-channel[j-1,i]])
        pts.append(((pos+.5)*2-offset)/scale)
        scores.append(channel[j,i])
    return np.array(pts),np.array(scores)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--fig5',type=Path,required=True)
    cli.add_argument('--model',type=Path,default=ROOT/'local/higher.pth')
    cli.add_argument('--out',type=Path,default=ROOT/'results/fig5.json')
    cli.add_argument('--threads',type=int,default=3)
    args = cli.parse_args()
    args.model.parent.mkdir(exist_ok=True,parents=True)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(args.threads)
    fetch(URL,args.model,SHA)
    net = Higher(args.model)
    rgb = cv2.imdecode(np.fromfile(args.fig5,dtype=np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
    if rgb.shape[:2] != (1199,1647):
        raise ValueError(f'请提供原图 5，当前像素尺寸 {rgb.shape}')
    # 图 5A 作为输入，图 5B 的红点中心按两幅画面边界配准后仅作比较。
    frame = rgb[40:555,53:784]
    ref = np.array([[1117,134],[1446,175],[1128,458],[1330,494]])-[912,40]
    ref = ref*[731/730,1]
    pts,score = infer(net,frame)
    err = np.linalg.norm(pts-ref,axis=1)
    result = dict(input_sha=digest(args.fig5),model_sha=SHA,order='A B C D',predicted_px=pts,
                  heat_peak=score,figure_approx_px=ref,error_px=err,ratio=err/np.linalg.norm(ref[1]-ref[0]))
    logger.info('{}',result)
    save(args.out,result)


if __name__=='__main__':
    main()
