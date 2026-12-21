"""按同一采样索引读取图像与状态。回放不插值探头或灰度。"""
from functools import lru_cache
import json

import numpy as np

from ..isc import Window


class Recording:
    def __init__(self,folder,cfg,route,chunk=500):
        from renal_sim.imaging import fan_grid
        from renal_sim.io import config
        self.folder = folder
        self.info = {}
        if (folder/'summary.json').is_file():
            with (folder/'summary.json').open(encoding='utf8') as f:
                self.info = json.load(f)
            chunk = self.info['options']['chunk']
        self.chunk = chunk
        self.hz = cfg['control']['image_hz']
        self.total = self.info.get('capture_frames',0)
        self.beam = config()['beam']
        rc = config()
        points,self.fan = fan_grid(rc)
        origin = self.beam['origin_mm']
        settings = dict(cfg['isc'],angle_deg=2*rc['sweep']['half_angle_deg'],
                        radial_mm=np.array(cfg['audit']['usforce_mm'])+origin)
        self.roi = Window(settings,points[:,:,0],points[:,:,2]+origin).mask
        with np.load(route,allow_pickle=False) as a:
            self.task = str(a['task'])
            self.arc = a['arc']
            self.lanes = a['lane']
            self.xy = a['xyz'][:,:2]
        if self.info:
            from renal_sim.io import digest
            if self.info['options']['kidney']!=self.task or self.info['route_sha256']!=digest(route):
                raise ValueError('路径与采集不匹配')
            if self.info['config']['image_hz']!=self.hz:
                raise ValueError('采样率与采集不匹配')

    @lru_cache(maxsize=2)
    def block(self,key):
        with np.load(self.folder/f'frames/{key:04d}.npz',allow_pickle=False) as f:
            return {k:f[k] for k in f.files}

    def packet(self,index):
        if index<1 or (self.total and index>self.total):
            raise IndexError(index)
        group,i = divmod(index-1,self.chunk)
        data = self.block(group)
        result = {k:v[i] for k,v in data.items()}
        if result['index']!=index or result['tick']*self.hz//125!=index:
            raise ValueError('时钟和图像编号不一致')
        result['coverage'] = np.mean(result['support'][self.roi]>0)
        result['time'] = result['tick']/125
        result['lane'] = self.lanes[np.argmin(abs(self.arc-result['arc_mm']))]
        return result

    def history(self,index,seconds):
        a,b = max(0,index-round(seconds*self.hz)),index
        forces = []
        while a<b:
            k,lo = divmod(a,self.chunk)
            hi = min(b-k*self.chunk,self.chunk)
            data = self.block(k)
            forces.append(np.stack([data[key][lo:hi] for key in ['target_n','force_n']]))
            a += hi-lo
        return np.concatenate(forces,axis=1)

    def selection(self,start,stop,fps,speed):
        if start<0 or stop<=start or fps<=0 or speed<=0 or fps>self.hz*speed:
            raise ValueError('回放区间或帧率无效')
        step = self.hz*speed/fps
        times = np.arange(max(1,round(start*self.hz)),round(stop*self.hz)+.01,step)
        ids = np.rint(times).astype(int)
        if not ids.size or (self.total and ids[-1]>self.total) or (np.diff(ids)<1).any():
            raise ValueError('回放越界或重复帧')
        return ids
