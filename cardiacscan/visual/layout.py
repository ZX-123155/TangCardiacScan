"""1920 × 1080 同步监视画面。灰度的固定显示窗宽不进入反馈计算。"""
from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

INK = '#F1F5F7'
SECOND = '#ABBEC8'
SOFT = '#819DAA'
LINE = '#2C414C'
TEAL = '#60E0D1'
ORANGE = '#F4B46F'
PANEL = '#10212D'
BG = '#091620'
TOP = 104
LEFT = 32
SCENE = (1176,734)
FONTS = Path(os.environ.get('WINDIR',''))/'Fonts'


@lru_cache(maxsize=32)
def font(size,face):
    fonts = {'bold':'msyhbd.ttc','base':'msyh.ttc','mono':'consola.ttf','num':'bahnschrift.ttf'}
    return ImageFont.truetype(str(FONTS/fonts[face]),size)


def text(draw,x,y,value,size,color=INK,face='base',anchor='lm'):
    draw.text((x,y),str(value),font=font(size,face),fill=color,anchor=anchor)


def timecode(seconds):
    mins = int(seconds//60)
    return f'{mins:02d}:{seconds-mins*60:06.3f}'


def background(rec):
    img = Image.new('RGB',(1920,1080),BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((35,28,41,75),3,TEAL)
    text(d,60,48,'肾脏超声连续扫查',36,INK,'bold')
    text(d,397,52,'UR5   /   软体模运动跟随',24,SECOND)
    d.rounded_rectangle((1224,TOP,1887,837),12,'#03090E',outline=LINE,width=1)
    d.line((1254,176,1858,176),LINE,1)
    plane = '长轴' if rec.task=='long' else '横轴'
    text(d,1255,138,'B 模超声   ·   '+plane,27,INK,'bold')
    text(d,1857,140,rec.label+' 重切片',21,SECOND,'base','rm')
    d.line((1254,767,1858,767),LINE,1)
    d.line((32,866,1887,866),LINE,2)
    d.line((983,889,983,1050),LINE,1)
    d.line((1498,889,1498,1050),LINE,1)
    text(d,40,912,'法向接触力',22,SECOND)
    text(d,1020,912,'累计扫查距离',22,SECOND)
    return img


def ultrasound(img,d,r,rec,gain):
    size = 562
    left,top,width,height = rec.image_box(1552-size//2,190,size)
    pixels = cv2.resize(rec.display(r,gain),(width,height),interpolation=cv2.INTER_LINEAR)
    img.paste(Image.fromarray(pixels),(left,top))
    for depth in range(0,141,10):
        y = round(top+depth/rec.beam['depth_mm']*height)
        d.line((1812,y,1825 if depth%20==0 else 1819,y),SOFT,2)
        if not depth%20:
            text(d,1834,y,depth,16,SECOND,'mono')
    text(d,1867,744,'mm',15,SOFT,'mono','rm')
    label = f"环带覆盖  {r['coverage']:.1%}" if np.any(r['bmode']) else '当前无超声回波'
    text(d,1256,803,label,21,SECOND)
    text(d,1855,803,f"转角指令  {r['angle']:+.2f}°",21,TEAL,'base','rm')


def force(d,rec,r,seconds=10):
    text(d,39,967,f"{r['force_n']:.2f}",53,TEAL,'num')
    text(d,184,973,'N',25,SECOND,'num')
    text(d,40,1032,f"目标  {r['target_n']:.2f} N",20,ORANGE)
    h = rec.history(int(r['index']),seconds)
    lo,hi = (7.,13.) if np.all((h>=7)&(h<=13)) else (0.,15.)
    left,right = 322,943
    bottom,top = 1024,900
    x = np.linspace(left,right,seconds*rec.hz)[-h.shape[1]:]
    for val in (lo,(lo+hi)/2,hi):
        y = bottom-(val-lo)/(hi-lo)*(bottom-top)
        d.line((left,y,right,y),LINE,1)
        text(d,left-10,y,f'{val:g}',17,SOFT,'mono','rm')
    text(d,left,1045,f'−{seconds} s',16,SOFT,'mono')
    text(d,right,1045,'0 s',16,SOFT,'mono','rm')
    for data,color in zip(h,(ORANGE,TEAL)):
        y = bottom-np.clip((data-lo)/(hi-lo),0,1)*(bottom-top)
        pts = list(zip(x[::2].astype(int).tolist(),y[::2].astype(int).tolist()))
        pts.append((right,int(y[-1])))
        d.line(pts,color,2 if color==ORANGE else 3,joint='curve')
    d.ellipse((right-4,y[-1]-4,right+4,y[-1]+4),fill=TEAL)


def progress(d,rec,r):
    length = rec.arc[-1]
    arc = r['arc_mm']
    text(d,1019,971,f'{arc:.1f}',50,INK,'num')
    text(d,1187,975,f'/ {length:.1f} mm',26,SECOND,'num')
    text(d,1466,917,f'{arc/length:.1%}',24,TEAL,'num','rm')
    for j in range(8):
        x = 1020+j*56
        d.rounded_rectangle((x,1025,x+49,1033),3,LINE)
        val = max(0,min(1.,8*arc/length-j))
        if val>0:
            d.rounded_rectangle((x,1025,x+49*val,1033),3,TEAL)
    coords = rec.xy
    if rec.task=='transverse':
        coords = np.column_stack([-coords[:,1],coords[:,0]])
    span = np.ptp(coords,axis=0)
    points = (coords-coords.min(0))/np.maximum(span,1e-9)*[274,133]+[1552,905]
    if span[1]<1e-9:
        points[:,1] = 970
    k = np.searchsorted(rec.arc,arc,side='right')
    d.line(list(map(tuple,points)),LINE,3,joint='curve')
    dot = [np.interp(arc,rec.arc,p) for p in points.T]
    d.line([*map(tuple,points[:k]),tuple(dot)],TEAL,3,joint='curve')
    x,y = dot
    d.ellipse((x-8,y-8,x+8,y+8),fill=ORANGE,outline=INK,width=2)
    for c,point in zip('AB',(points[0],points[-1])):
        u,v = point
        text(d,u-19 if u<1650 else u+10,v,c,17,SOFT,'mono')


def overlay(bg,scene,detail,rec,r,speed,gain):
    img = bg.copy()
    img.paste(Image.fromarray(scene),(LEFT,TOP))
    d = ImageDraw.Draw(img)
    if detail is not None:
        d.rectangle((49,589,407,820),PANEL,outline='#527284',width=2)
        img.paste(Image.fromarray(detail),(52,592))
        text(d,68,615,'声束切面' if rec.native else '探头特写',18,INK,'bold')
    if rec.native:
        text(d,1256,747,'448 px   同位姿高清重切' if rec.hd else '112 px   控制输入',15,SOFT)
        text(d,824,53,'自适应力控' if not rec.info['options']['fixed_force'] else '固定目标力',21,TEAL)
        text(d,981,53,'三维有限元体模',21,SECOND)
    text(d,1342,50,'仿真回放',23,SECOND)
    text(d,1475,51,f'{speed:g}×' if speed else '定格',24,TEAL,'num' if speed else 'base')
    text(d,1883,51,timecode(r['time']),36,INK,'mono','rm')
    line = f"第 {r['lane']:02d} / 08 线" if r['lane'] else '换行'
    state = '运动补偿中' if r['tracking'] else '视觉在线'
    if r['stage']!='follow':
        line = '进给前' if r['arc_mm']<1e-6 else '进给结束'
        state = {'approach':'接近','search':'找面','ramp':'升力','settle':'稳力',
                 'release':'卸载','done':'完成'}.get(str(r['stage']),'接触准备')
    d.rounded_rectangle((53,125,390,172),8,'#0D1D28')
    d.ellipse((72,143,82,153),fill=TEAL)
    text(d,96,147,state,20,TEAL)
    text(d,363,147,line,20,INK,'base','rm')
    ultrasound(img,d,r,rec,gain)
    force(d,rec,r)
    progress(d,rec,r)
    return img
