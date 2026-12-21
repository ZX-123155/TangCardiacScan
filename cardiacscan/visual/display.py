"""直接显示同一采集帧的场景、探头局部与 B 模。"""
import cv2
from PIL import Image

from ..common import simulator
from .gpu import Scene
from .layout import SCENE,background,overlay
from .recording import Recording

WIDE = ([.078,-.047,.232],[-.78,-1.,.556],1.42,.767)
TRANSVERSE_VIEW = ([.078,-.047,.265],[-.78,-1.,.556],1.42,.812)
LONG_VIEW = ([.102,-.051,.264],[-.88,-1.,.52],1.47,.820)
CLOSE = ([.301,-.198,.124],[-.40,-1.,.65],.455,.154)


class Display:
    def __init__(self,cfg,run,route,size=SCENE):
        from renal_sim.rig import Rig
        from renal_sim.io import config
        self.rec = Recording(run,cfg,route)
        self.back = background(self.rec)
        self.view = LONG_VIEW if self.rec.task=='long' else WIDE
        if self.rec.native and self.rec.task=='transverse':
            self.view = TRANSVERSE_VIEW
        self.rig = Rig(cfg['lmr'],config())
        self.scene = Scene(self.rig,simulator(cfg),self.rec.info.get('config',cfg['control']),size,
                           native=self.rec.model(cfg))
        self.renderer = self.scene.ctx.info['GL_RENDERER']

    def screen(self,index,speed,gain):
        packet = self.rec.packet(index)
        wide = self.scene.image(packet,*self.view)
        if self.rec.native:
            direction = [-.34,-1.,.31] if self.rec.task=='long' else [-1.,.32,.31]
            detail = self.scene.image(packet,[.3,-.2,.089],direction,.407,.154,section=True)
        else:
            detail = self.scene.image(packet,*CLOSE)
        detail = cv2.resize(detail,(352,225),interpolation=cv2.INTER_AREA)
        return overlay(self.back,wide,detail,self.rec,packet,speed,gain)

    def photo(self,index):
        return Image.fromarray(self.scene.image(self.rec.packet(index),*self.view))

    def section(self,index):
        packet = self.rec.packet(index)
        pixels = self.rec.high_resolution(packet)
        tip = packet['probe'][:3,3]
        side = -.50 if self.rec.task=='long' else -.16
        direction = packet['probe'][:3,:3] @ [-1.,side,-.43]
        rgb = self.scene.cutaway(packet,pixels,(tip+[0,0,-.009],direction,.62,.232))
        return Image.fromarray(rgb)

    def close(self):
        self.scene.close()
