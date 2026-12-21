"""按同一采样索引读取图像与状态。回放不插值探头或灰度。"""
from functools import lru_cache
import json

import numpy as np

from ..isc import Window


@lru_cache(maxsize=16)
def force_columns(rec,key):
    # 10 s 历史跨越多个块。只缓存小型力序列，避免挤出当前帧的三维场。
    with np.load(rec.folder/f'frames/{key:04d}.npz',allow_pickle=False) as f:
        return np.stack([f['target_n'],f['force_n']])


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
        self.native = self.info.get('trusted')
        self.label = 'USForce'
        self.hd = False
        self.hd_timeout = 0.
        self.window = [0,255]
        if self.native:
            from ..trusted.source import extension
            self.beam = self.native['parameters']['probe']
            self.window = cfg['visual']['display_window']
            context = self.info['trusted_settings']
            self.label = 'TRUSTED  ·  '+self.native['case']
            with extension(cfg) as api:
                if api.volume.P!=self.beam or self.info['options']['case']!=self.native['case']:
                    raise ValueError('声束或病例与录制不一致')
                points,self.fan,_ = api.volume.fan(self.beam['image_px'])
            origin = self.beam['origin_mm']
            settings = dict(self.info['isc'],angle_deg=context['aperture_deg'],
                            radial_mm=np.array(context['radial_mm'])+origin)
        else:
            rc = config()
            self.beam = rc['beam']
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
            self.trim_route()
            from renal_sim.io import digest
            if self.info['options']['kidney']!=self.task or self.info['route_sha256']!=digest(route):
                raise ValueError('路径与采集不匹配')
            if self.info['config']['image_hz']!=self.hz:
                raise ValueError('采样率与采集不匹配')

    def trim_route(self):
        lo,hi = self.info['options']['lanes']
        start = np.flatnonzero(self.lanes==lo)[0]
        stop = np.flatnonzero(self.lanes==hi)[-1]+1
        arc = self.arc-self.arc[start]
        if 'length_mm' in self.info:
            stop = min(stop,np.searchsorted(arc,self.info['length_mm']-1e-7)+1)
        self.arc,self.xy,self.lanes = (v[start:stop] for v in (arc,self.xy,self.lanes))

    def model(self,cfg):
        if self.native:
            from .native import NativeModel
            return NativeModel(cfg,self.native)
        return None

    def high_resolution(self,packet):
        from ..trusted.hd import read
        data = read(self.folder,packet,self.native['prepared']['native.npy'],self.hd_timeout)
        if data.shape!=(self.beam['high_px'],)*2:
            raise ValueError('显示分辨率不符')
        return data

    def display(self,packet,gain):
        data = self.high_resolution(packet) if self.hd else packet['bmode']
        lo,hi = self.window
        if not 0<=lo<hi<=255:
            raise ValueError('显示窗无效')
        return np.clip((data.astype('f')-lo)*(255.*gain/(hi-lo)),0,255).astype('uint8')

    def display_meta(self):
        if not self.native:
            return {}
        return dict(source=self.native['source'],case=self.native['case'],display_window=self.window,
                    native_hd=self.hd,display_px=self.beam['high_px' if self.hd else 'image_px'])

    def image_box(self,x,y,size):
        if not self.native:
            return x,y,size,size
        height = round(size*self.beam['depth_mm']/self.beam['width_mm'])
        return x,y+(size-height)//2,size,height

    @lru_cache(maxsize=2)
    def block(self,key):
        with np.load(self.folder/f'frames/{key:04d}.npz',allow_pickle=False) as f:
            return {k:f[k] for k in f.files}

    def packet(self,index):
        if index<1 or (self.total and index>self.total):
            raise IndexError(index)
        group,i = divmod(index-1,self.chunk)
        data = self.block(group)
        if ('u_m' in data)!=bool(getattr(self,'native',False)):
            raise ValueError('三维场必须用相应的 TRUSTED 采集摘要重放')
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
            forces.append(force_columns(self,k)[:,lo:hi])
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
