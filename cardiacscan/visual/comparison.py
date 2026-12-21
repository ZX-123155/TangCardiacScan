"""相同运动时间下显示两套控制记录。折线只绘制到当前反馈拍。"""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from .layout import INK, SECOND, SOFT, LINE, TEAL, ORANGE, BG, text

SIDES = (34, 976)
ECHO_BOX = (510, 176, 400)
SIZE = (494, 400)
COLORS = (ORANGE, TEAL)
CAMERA = ([.300, -.211, .109], [-.07, -1., .63], .410, .099)


def background(pair):
    base = Image.new('RGB', (1920, 1080), BG)
    d = ImageDraw.Draw(base)
    d.rounded_rectangle((34, 28, 40, 74), 3, TEAL)
    text(d, 58, 48, '接触后的运动跟随', 36, INK, 'bold')
    name = '横轴' if pair[0].rec.task == 'transverse' else '长轴'
    text(d, 422, 53, f'肾脏{name}    /    同一仿体运动    /    关闭图像转角修正', 23, SECOND)
    text(d, 1500, 53, '仿真回放    1×', 23, SECOND, 'base', 'rm')
    d.line((34, 96, 1886, 96), LINE, 2)
    d.line((960, 116, 960, 706), LINE)
    for i, x in enumerate(SIDES):
        title = ('A     接触后冻结视觉参考', 'B     接触后更新视觉参考')[i]
        text(d, x, 136, title, 27, COLORS[i], 'bold')
        text(d, x+910, 136, pair[i].rec.label+'   /   B 模重切片', 20, SECOND, 'base', 'rm')
        for j, label in enumerate(('切向偏差', '法向接触力', '扫查进给', '参考帧距今')):
            text(d, x+228*j+5, 618, label, 21, SECOND)
    d.line((34, 720, 1886, 720), LINE)
    graph_base(d, pair)
    return base


def graph_base(d, pair):
    text(d, 38, 763, '切向偏差  /  mm', 24, INK, 'bold')
    text(d, 266, 765, '以各组当前进给位置对应的仿体表面点为目标', 20, SECOND)
    text(d, 1190, 765, '全周期均方根误差', 20, SECOND)
    for k, run in enumerate(pair):
        x = 1395+248*k
        d.line((x, 763, x+35, 763), COLORS[k], 4)
        text(d, x+46, 764, f"{'AB'[k]}   {run.rms:.2f} mm", 23, COLORS[k], 'mono')
    for mm in (0, 2, 4, 6, 8):
        y = 1000-24*mm
        d.line((82, y, 1840, y), LINE)
        text(d, 63, y, mm, 18, SOFT, 'mono', 'rm')
    for t in np.linspace(0, pair[0].duration, 9):
        x = 82+1758*t/pair[0].duration
        d.line((x, 1000, x, 1009), SOFT)
        text(d, x, 1036, f'{t:g} s', 19, SECOND, 'mono', 'mm')


def panel(img, d, scene, run, packet, k, gain):
    x = SIDES[k]
    offset, top, size = ECHO_BOX
    close = scene.image(packet, *CAMERA)
    img.paste(Image.fromarray(close), (x, top))
    echo = run.rec.display(packet,gain)
    left,y,w,h = run.rec.image_box(x+offset,top,size)
    img.paste(Image.fromarray(cv2.resize(echo, (w, h))), (left, y))
    status = '参考冻结' if not k else ('运动补偿中' if packet['tracking'] else '视觉在线')
    d.rounded_rectangle((x+13, top+14, x+162, top+58), 7, BG)
    d.ellipse((x+26, top+31, x+36, top+41), fill=COLORS[k])
    text(d, x+48, top+35, status, 20, COLORS[k])
    values = run.read(packet)
    age = values[-1]
    age_text = f'{age:.2f} s' if age>=1 else f'{1000*age:.0f} ms'
    items = (f'{values[0]:.2f} mm', f'{values[1]:.2f} N', f'{values[2]:.2f} mm', age_text)
    for j, value in enumerate(items):
        text(d, x+5+228*j, 670, value, 35, INK if j in (1, 2) else COLORS[k], 'num')
    return values


def frame(bg, scene, runs, packets, gain):
    img = bg.copy()
    d = ImageDraw.Draw(img)
    t = packets[0]['time']-runs[0].start
    text(d, 1886, 50, f'{t:05.2f} / {runs[0].duration:g} s', 32, INK, 'mono', 'rm')
    row = []
    for i, (run, packet) in enumerate(zip(runs, packets, strict=True)):
        row.extend(panel(img, d, scene, run, packet, i, gain))
        j = int(packet['tick'])-run.tick0
        x = 82+1758*np.arange(j+1)/len(run.errors)
        y = 1000-24*run.errors[:j+1]
        if j:
            d.line(list(zip(x, y)), COLORS[i], 4, joint='curve')
        d.ellipse((x[-1]-6, y[-1]-6, x[-1]+6, y[-1]+6), fill=COLORS[i], outline=INK, width=1)
    return img, row
