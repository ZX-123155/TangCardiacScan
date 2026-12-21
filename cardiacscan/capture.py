"""在控制步发令之前同步截取关节、探头、仿体形变及原始重切片。"""
from pathlib import Path
import numpy as np


class Capture:
    def __init__(self,out,chunk):
        self.root = Path(out)/'frames'
        self.root.mkdir()
        self.chunk = chunk
        self.rows = []
        self.part = 0
        self.total = 0
        self.last = 0

    def before(self,arm,images,session,clock,probe):
        if images.last_frame<=self.last:
            return None
        self.last = images.last_frame
        body = images.body
        motion = body.motion(clock.tick/125)
        if session.approach.phase!='follow':
            p = motion[:3,:3].T @ (probe[:3,3]-motion[:3,3])*1000
            r = motion[:3,:3].T @ probe[:3,:3]
            images.echo.scan(p,r,body.surface.depth>0)
        im,valid = images.echo.frame
        if hasattr(images.echo,'packet'):
            data = images.echo.packet()
        else:
            data = dict(surface_mm=(body.surface.field[:,:,-1]*1000).astype('float32'))
        return dict(tick=clock.tick,q=arm.q.copy(),probe=probe.copy(),motion=motion,
                    bmode=im,support=valid,index=self.last,angle=session.watch.steering,**data)

    def after(self,packet,row):
        if packet is None:
            return
        packet.update(stage=row[1],arc_mm=row[2],force_n=row[3],target_n=row[4],
                      tracking=row[9],rtde=row[10],reference=row[11],rgbd=row[17],sample=row[18])
        self.rows.append(packet)
        self.total += 1
        if len(self.rows)>=self.chunk:
            self.flush()

    def flush(self):
        if self.rows:
            with (self.root/f'{self.part:04d}.npz').open('wb') as stream:
                np.savez_compressed(stream,**{k:np.stack([r[k] for r in self.rows]) for k in self.rows[0]})
            self.rows.clear()
            self.part += 1
