"""从实测反馈位姿反解原生扇区。独立评估只写入日志，不参与控制。"""
import numpy as np

from ..common import transform
from ..isc import Window
from .source import ACOUSTIC, extension


class NativeEcho:
    def __init__(self,cfg,body,task,case):
        self.surface = body.surface
        self.tissue = self.surface.tissue
        self.task = task
        self.shift = body.shift
        with extension(cfg) as api:
            if case not in api.common.cases:
                raise ValueError('未准备指定的 TRUSTED 病例')
            self.volume = api.volume.Native(case)
            self.p = api.volume.P
            self.eval = api.volume.C
            self.quality = api.volume.image_quality
        self.size = self.p['image_px']
        grid,fan,self.roi = self.volume.grids[self.size]
        settings = dict(cfg['isc'],angle_deg=cfg['trusted']['aperture_deg'],
                        radial_mm=np.array(cfg['trusted']['radial_mm'])+self.p['origin_mm'])
        self.window = Window(settings,grid[...,0],grid[...,2]+self.p['origin_mm'])
        if not fan[self.window.mask].all():
            raise ValueError('积分窗超出原生成像扇区')
        self.min_sector = cfg['kidney']['sector_coverage']
        self.fields = ('direct_fraction min_sector_coverage gray_padded image_iq native_coverage '
                       'inverse_mm technical pelvis_mm fem_force_n depth_mm min_j overlap_mm mask_span_mm')
        if task=='long':
            self.fields += ' angle_rad center_mm span_ratio joint dual pole_check'
        self.frame = self.metrics = None
        self.pose = np.eye(4)

    def evaluate(self,values):
        force = self.surface.force_n
        common = (force,self.surface.depth*1000,self.j,self.overlap)
        if self.task=='long':
            m = self.volume.score(self.tissue,self.pose,values,force)
            g = m['geos'][0]
            return (m['iq'],m['coverage'],m['inverse_mm'],int(m['technical']),g['distance_mm'],
                    *common,m['span_mm'],g['angle_rad'],g['center_mm'],g['span_ratio'],
                    int(m['joint']),int(m['dual']),int(m['pole_check']))
        # 横轴只报技术判据与可量测的肾盂离面距离，禁用长轴通过率。
        iq = self.quality(values['image'],self.roi,self.eval)['iq']
        ok = (values['coverage']>=self.eval['min_coverage'] and iq>=self.eval['quality']
              and force>=self.eval['min_force_n'])
        pelvis = self.volume.deform(self.tissue)[0,0]
        off = abs(transform(np.linalg.inv(self.pose),pelvis)[1])*1000
        span = values['seg'].any(0).sum()*self.p['width_mm']/self.size
        return iq,values['coverage'],values['inverse_mm'],int(ok),off,*common,span

    def scan(self,tip_mm,r,coupled):
        self.pose[:3,:3] = r @ ACOUSTIC[:3,:3]
        self.pose[:3,3] = tip_mm*.001-self.shift
        self.j,self.overlap = self.surface.observe()
        if coupled and self.surface.force_n>0:
            values = self.volume.slice(self.tissue,self.pose)
        else:
            blank = np.zeros((self.size,self.size),np.uint8)
            values = dict(image=blank,valid=blank.astype(bool),coverage=0.,seg=blank,inverse_mm=0.)
        s = self.surface.stats
        s['max_inverse_mm'] = max(s['max_inverse_mm'],values['inverse_mm'])
        b,valid = values['image'],values['valid']
        self.frame = b,valid.astype(np.uint8)*2
        w = self.window
        observed = valid[w.mask]
        bins = np.bincount(w.indices[observed],minlength=len(w.count))
        read = w.read(b,valid=observed,min_sector=self.min_sector)
        self.metrics = (read.coverage,float(np.min(bins/w.count)),float(b[w.mask].mean()/255),
                        *self.evaluate(values))
        return read

    def score(self):
        return self.metrics

    def packet(self):
        state = self.surface.state
        return dict(u_m=state.u.astype('float32'),acoustic=self.pose.copy(),min_j=self.j,
                    overlap_mm=self.overlap,depth_mm=self.surface.depth*1000,fem_force_n=self.surface.force_n)
