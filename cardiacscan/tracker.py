"""全视野仿真点云接入真机 PhantomTemplate。局部形变在曝光时刻采样。"""
from collections import deque
import numpy as np
from scipy.ndimage import map_coordinates

from .common import transform


class SurfaceTracker:
    def __init__(self,body,settings):
        from tools.vision_recon.phantom_registration import PhantomTemplate
        self.body = body
        self.rng = np.random.default_rng(settings['seed'])
        self.noise = settings['depth_noise_mm']*.001
        a,b,c,d = settings['kidney_mm']
        x,y = np.meshgrid(np.arange(a,b,settings['pitch_mm']),np.arange(c,d,settings['pitch_mm']))
        xy = np.c_[x.ravel(),y.ravel()]*.001+body.origin[:2]-body.shift[:2]
        self.base = np.c_[xy,body.surface.surface(*xy.T)] + body.shift
        self.xy = body.surface.coords(xy).T
        self.template = PhantomTemplate(self.base,max_points=settings['max_points'])
        self.visible = np.arange(len(self.template.points))
        self.prev = self.template.initial_pose
        self.history = deque(maxlen=settings['history'])
        self.errors = []

    def capture(self,t,tip):
        surface = self.body.surface
        state = surface.state if hasattr(surface,'state') else surface.field[:,:,-1].copy()
        self.history.append((t,tip.copy(),state))

    def estimate(self,t):
        truth = self.body.motion(t)
        p = self.base.copy()
        tip = None
        last = next((frame for frame in reversed(self.history) if frame[0]<=t),None)
        if last is not None and hasattr(last[2],'top'):
            if last[2].solution is not None:
                for d,field in enumerate(np.moveaxis(last[2].top(),-1,0)):
                    p[:,d] += map_coordinates(field,self.xy,order=1,mode='nearest')
                tip = last[1]
        elif last is not None and np.any(last[2]):
            p[:,2] -= map_coordinates(last[2],self.xy,order=1,cval=0)
            tip = last[1]
        pts = transform(truth,p)
        pts[:,2] += self.rng.normal(0,self.noise,len(pts))
        kwargs = dict(reference_indices=self.visible,scan_fit=True,contact_tip_base=tip)
        try:
            match = self.template.track(pts,self.prev,alternatives=False,continuous_scan=True,**kwargs)
        except ValueError:
            match = self.template.track(pts,self.prev,alternatives=True,**kwargs)
        self.prev = match.pose
        motion = match.pose @ np.linalg.inv(self.template.initial_pose)
        delta = transform(motion,self.body.origin)-transform(truth,self.body.origin)
        self.errors.append((t,np.linalg.norm(delta)*1000,match.rmse_m*1000))
        return motion,dict(registration_backend='PhantomTemplate',live_overlap=match.live_overlap,
                           reference_overlap=match.template_overlap,observability=match.observability)
