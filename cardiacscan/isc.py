"""Tang Table 1。极坐标窗在笛卡尔像素上积分，角度为度。"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Reading:
    gray: float
    phi: float | None
    left: int
    right: int
    coverage: float


def invalid_sides(active, rule):
    if not active.any():
        return 0,0
    if rule == 'edge':
        return int(np.argmax(active)),int(np.argmax(active[::-1]))
    if rule == 'halves':
        l,r = np.split(~active,2)
        return int(l.sum()),int(r.sum())
    if rule == 'central':
        runs = np.where(np.diff(np.r_[0,active,0]))[0].reshape(-1,2)
        lo,hi = min(runs,key=lambda v: (abs(v.mean()-len(active)/2),v[0]-v[1]))
        a,b = ~active[:lo][::-1], ~active[hi:]
        return int(np.cumprod(a).sum()),int(np.cumprod(b).sum())
    raise ValueError('未知分区判据')


class Window:
    def __init__(self, cfg, x=None, z=None):
        self.cfg = cfg
        half = cfg['angle_deg']/2
        near,far = cfg['radial_mm']
        pitch = cfg['step_mm']
        self.alpha = 2*half/cfg['bins']
        if not (0<near<far and 0<half<90 and 0<pitch<far and cfg['bins']%2==0):
            raise ValueError('环带配置无效')
        if x is None:
            m = int(np.ceil(far/pitch))
            x,z = np.meshgrid((np.arange(-m,m)+.5)*pitch,(np.arange(m)+.5)*pitch)
        theta = np.degrees(np.arctan2(x,z))
        radius = np.hypot(x,z)
        self.mask = (abs(theta)<half)&(radius>=near)&(radius<far)
        self.points = np.stack([x[self.mask],z[self.mask]],axis=1)
        self.indices = ((theta[self.mask]+half)/self.alpha).astype(int)
        self.count = np.bincount(self.indices,minlength=cfg['bins'])
        if len(self.count)!=cfg['bins'] or np.any(self.count==0):
            raise ValueError('扇区没有有效像素')

    def read(self, pixels, coverage=1., *, valid=None, min_sector=0.):
        if pixels.ndim==2:
            pixels = pixels[self.mask]
        if pixels.shape != self.indices.shape or pixels.dtype!=np.uint8:
            raise ValueError('需要与环带同形的 8 位灰度')
        if valid is None:
            observed = np.ones(len(pixels),dtype=bool)
        else:
            observed = valid[self.mask] if valid.ndim==2 else valid
            if observed.shape!=self.indices.shape or observed.dtype!=np.bool_:
                raise ValueError('覆盖掩膜无效')
            coverage = float(np.mean(observed))
        ids = self.indices[observed]
        n = np.bincount(ids,minlength=len(self.count))
        sums = np.bincount(ids,weights=pixels[observed],minlength=len(self.count))
        gray = float(sums.sum()/max(1,n.sum())/255)
        gated = gray<=self.cfg['mean_gate'] or coverage<self.cfg['minimum_coverage']
        if gated or (n==0).any() or np.min(n/self.count)<min_sector:
            return Reading(gray,None,0,0,coverage)
        mu = sums/n
        if np.ptp(mu)<1e-8:
            return Reading(gray,None,0,0,coverage)
        a,b = invalid_sides(mu>gray*255,self.cfg['rule'])
        # +rx 使 +Z 向 -Y（画面左）转动，从图像左到右分箱，a=左侧无效，b=右侧无效。
        return Reading(gray,self.cfg['gain']*(b-a)*self.alpha/2,a,b,coverage)


def update(angle, reading, ctrl):
    if reading.phi is None:
        return angle
    step = ctrl['slew_deg_s']/ctrl['update_hz']
    limit = ctrl['max_steer_deg']
    return float(np.clip(angle+np.clip(reading.phi,-step,step),-limit,limit))
