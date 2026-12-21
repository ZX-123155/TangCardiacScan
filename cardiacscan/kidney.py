"""将真机控制器产生的探头位姿送入现有肾脏体数据与材料形变重切片。"""
import numpy as np

from .isc import Window


def material(solid):
    from renal_sim.tissue import Tissue
    from renal_sim.rig import tf

    class Frame(Tissue):
        """复用 Tissue 的可逆形变，保持力传感器和图像共享同一块仿体。"""
        def __init__(self, surface):
            self.solid = surface
            self.xy = np.array(surface.cfg['block_center_xy_m'])
            self.base = surface.cfg['block_base_m']
            self.plane = surface.surface(*self.xy)
            self.chart = tf([*self.xy,self.plane],np.diag([1.,-1.,-1.]))
            self.grid_top = surface.surface(*np.moveaxis(surface.xy,2,0))
            self.sample = {}

        def observe(self, position, rotation, coupled):
            # 成像模块 +X 向右。控制器 +Y 沿声窗，+Z 指向仿体深处。
            axes = np.column_stack((rotation[:,1],-rotation[:,0],rotation[:,2]))
            self.sample = dict(tip=tf(position,axes),f_n=float(coupled))

    return Frame(solid)


class Kidney:
    def __init__(self,cfg,body,task):
        from renal_sim.io import config
        from renal_sim.imaging import Volume
        rc = config()
        self.volume = Volume(cfg['renal']/'data'/(task+'.npz'),rc,task)
        self.tissue = material(body.surface)
        self.shift = body.shift
        b = rc['beam']
        settings = dict(cfg['isc'],angle_deg=2*rc['sweep']['half_angle_deg'],
                        radial_mm=np.array(cfg['audit']['usforce_mm'])+b['origin_mm'])
        p = self.volume.points
        self.window = Window(settings,p[:,:,0],p[:,:,2]+b['origin_mm'])
        if not self.volume.fan[self.window.mask].all():
            raise ValueError('环带超出仿真成像扇区')
        self.min_sector = cfg['kidney']['sector_coverage']
        self.metrics = None
        self.frame = None

    def scan(self, tip_mm, r, coupled):
        self.tissue.observe(tip_mm*.001-self.shift,r,coupled)
        im,valid,_,_ = self.volume.sample(self.tissue)
        self.frame = im,valid
        w = self.window
        codes = valid[w.mask]
        observed = codes>0
        count = np.bincount(w.indices[observed],minlength=len(w.count))
        self.metrics = (float((codes==2).mean()),float(np.min(count/w.count)),
                        float(np.mean(im[w.mask])/255))
        return w.read(im,valid=observed,min_sector=self.min_sector)

    def score(self):
        return self.metrics
