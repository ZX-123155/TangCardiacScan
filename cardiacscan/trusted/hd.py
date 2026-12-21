"""从同一位姿和位移场重切高清帧，同时重新生成控制帧作无损校对。"""
import argparse
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
from time import monotonic,sleep

import numpy as np
from loguru import logger

from ..common import load,save,setup
from .source import directory,extension,sha


def signature(packet,data_id):
    digest = hashlib.sha256(data_id.encode('ascii'))
    for k in ('index','acoustic','u_m','bmode','support'):
        digest.update(np.ascontiguousarray(packet[k]).tobytes())
    return digest.hexdigest()


def path(folder,index):
    return folder/'native_hd'/f'{int(index):06d}.npz'


def read(folder,packet,data_id,timeout=0.):
    src = path(folder,packet['index'])
    if timeout>0.:
        # 生成端通过 rename 发布完整文件。等待期间禁止插帧、换分辨率或复用上一拍。
        deadline = monotonic()+timeout
        while not src.is_file():
            remaining = deadline-monotonic()
            if remaining<=0.:
                raise TimeoutError(f'未收到同一采样时刻的高清帧 {src}')
            sleep(min(.25,remaining))
    with np.load(src,allow_pickle=False) as f:
        if signature(packet,data_id)!=str(f['digest']):
            raise ValueError(f'高清切片与原始记录不匹配 {src}')
        return f['image']


class Reslicer:
    def __init__(self,cfg,case,fast=False):
        base = directory(cfg)
        self.case = case
        self.identity = sha(base/'prepared'/case/'native.npy')
        with extension(cfg) as api:
            self.volume = api.volume.Native(case)
            self.size = api.volume.P['high_px']
            grid = np.load('full/grid.npy',allow_pickle=False)
            warp = api.warp.Warp
            if fast:
                from .accel import accelerated
                warp = accelerated(api)
            i,j = np.array(grid.shape[:2])//2
            chart = api.common.tf(grid[i,j,-1],np.diag([1.,-1.,-1.]))
            self.tissue = SimpleNamespace(warp=warp(grid),chart=chart)

    def frame(self,packet):
        if packet['fem_force_n']<=0.:
            if packet['bmode'].any() or packet['support'].any():
                raise ValueError('无耦合时不应存在回波')
            return np.zeros((self.size,self.size),'uint8'),0.
        self.tissue.warp.set_field(packet['u_m'].astype(float))
        low = self.volume.slice(self.tissue,packet['acoustic'])
        if (not np.array_equal(low['image'],packet['bmode']) or
                not np.array_equal(low['valid'],packet['support']>0)):
            raise ValueError(f"不能复算采集时的控制帧 {packet['index']}")
        high = self.volume.slice(self.tissue,packet['acoustic'],n=self.size)
        return high['image'],high['inverse_mm']

    def cache(self,folder,packet):
        dst = path(folder,packet['index'])
        stamp = signature(packet,self.identity)
        if dst.exists():
            with np.load(dst,allow_pickle=False) as f:
                if str(f['digest'])!=stamp:
                    raise ValueError(f'已有异源高清切片 {dst}')
                return float(f['inverse_mm'])
        image,error = self.frame(packet)
        tmp = dst.with_suffix(f'.{os.getpid()}.tmp')
        with tmp.open('wb') as f:
            np.savez_compressed(f,image=image,inverse_mm=error,digest=stamp)
        tmp.replace(dst)
        return error


def blocks(folder,timeout,start=0):
    end = folder/'summary.json'
    k = start
    while True:
        cur = folder/f'frames/{k:04d}.npz'
        nxt = folder/f'frames/{k+1:04d}.npz'
        until = monotonic()+timeout
        while not nxt.is_file() and not end.is_file():
            if monotonic()>until:
                raise TimeoutError(f'未收到完整块 {k}')
            sleep(2.)
        if not cur.exists():
            return
        with np.load(cur,allow_pickle=False) as f:
            keys = ('index','tick','fem_force_n','acoustic','u_m','bmode','support')
            yield {name:f[name] for name in keys},not nxt.exists()
        k += 1


def generate(src,folder,args):
    folder.joinpath('native_hd').mkdir(exist_ok=True)
    errors = []
    matched = 0
    count = None
    start = args.prefill_from or 0
    if start and not (folder/f'frames/{start:04d}.npz').is_file():
        raise ValueError('预生成的起始块不存在')
    for j,(block,last) in enumerate(blocks(folder,args.timeout,start),start):
        indices = block['index']
        if count is None:
            count = int(indices[0])-1 if start else 0
        np.testing.assert_array_equal(indices,np.arange(count+1,count+len(indices)+1))
        count += len(indices)
        for i,key in enumerate(indices):
            sec = block['tick'][i]/125
            regular = (key-1)%args.stride==0
            detail = args.detail and args.detail[0]<=sec<=args.detail[1] and key%2==0
            if not (regular or detail or (last and key==block['index'][-1])):
                continue
            row = {name:arr[i] for name,arr in block.items()}
            errors.append(src.cache(folder,row))
            matched += int(row['fem_force_n']>0.)
        if j%10==0:
            logger.info('{} 读取到第 {} 块，已生成 {} 张高清重切片',folder.name,j,len(errors))
    meta = load(folder/'summary.json')
    if not errors or count!=meta['capture_frames']:
        raise ValueError('高清重切缺少采集块或末帧')
    if meta['trusted']['case']!=src.case or meta['trusted']['prepared']['native.npy']!=src.identity:
        raise ValueError('采集与回放的病例或原生体不匹配')
    report = dict(case=src.case,native_sha256=src.identity,frames=len(errors),stride=args.stride,
                  detail=args.detail,size=src.size,checked_control=matched,max_inverse_mm=max(errors))
    if args.prefill_from is not None:
        logger.info('仅预生成后段，完整清单由全程重切进程核验并写出 {}',report)
        return
    save(folder/'native_hd/index.json',report)
    logger.info('高清重切完成 {}',report)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('folder',type=Path)
    cli.add_argument('--case',required=True)
    cli.add_argument('--stride',type=int,default=16,help='以第 1 帧为起点，50 Hz 输入、25 fps 输出、8 倍速对应 16')
    cli.add_argument('--timeout',type=float,default=240)
    cli.add_argument('--detail',type=float,nargs=2,help='额外生成此时段的 25 fps 原速帧')
    cli.add_argument('--prefill-from',type=int,help='只预生成指定块到片尾，仍需运行从头开始的全程检查')
    cli.add_argument('--fast',action='store_true')
    args = cli.parse_args()
    cfg = setup()
    if args.detail and not 0<=args.detail[0]<args.detail[1]:
        cli.error('详细回放起止时间无效')
    if args.prefill_from is not None and args.prefill_from<1:
        cli.error('后段预生成需要从正编号块开始')
    if args.stride<=0 or args.case not in load(directory(cfg)/'config.yaml')['cases']:
        cli.error('病例或帧间隔有误')
    generate(Reslicer(cfg,args.case,args.fast),args.folder,args)
