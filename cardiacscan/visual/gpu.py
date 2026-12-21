"""离屏 OpenGL 渲染。所有机械臂关节变换由记录反馈通过原工程 Rig.fk 恢复。"""
from pathlib import Path

import moderngl as gl
import numpy as np

from .mesh import assembly,normalize

ROOT = Path(__file__).parent


def view(eye,focus):
    z = normalize(np.asarray(eye)-focus)
    x = normalize(np.cross([0.,0.,1.],z))
    y = np.cross(z,x)
    matrix = np.eye(4)
    matrix[:3,:3] = np.array([x,y,z])
    matrix[:3,3] = -matrix[:3,:3] @ eye
    return matrix


def camera(focus,direction,distance,span,aspect):
    eye = np.asarray(focus)+distance*normalize(np.asarray(direction))
    m = np.zeros((4,4))
    m[1,1] = 2*distance/span
    m[0,0] = m[1,1]/aspect
    near,far = .02,7.
    m[2,2],m[2,3] = -(far+near)/(far-near),-2*far*near/(far-near)
    m[3,2] = -1.
    return eye,m @ view(eye,focus)


def load_mesh(ctx,program,rig,sim):
    parts = []
    for item in assembly(rig,sim):
        data = ctx.buffer(item.mesh.tobytes())
        vao = ctx.vertex_array(program,[(data,'3f 3f','in_pos','in_normal')])
        rgb = tuple(x/255 for x in bytes.fromhex(item.color))
        parts.append((item.parent,vao,rgb,item.kind))
    return parts


class Scene:
    def __init__(self,rig,sim,ctrl,size,samples=4,shadow_size=2048):
        self.rig,self.size = rig,size
        self.shift = np.eye(4)
        self.shift[:3,3] = np.array(ctrl['phantom_shift_mm'])*.001
        ctx = self.ctx = gl.create_standalone_context(require=330)
        with (ROOT/'scene.vert').open(encoding='utf8') as vs,(ROOT/'scene.frag').open(encoding='utf8') as fs:
            self.program = ctx.program(vertex_shader=vs.read(),fragment_shader=fs.read())
        self.frame = ctx.simple_framebuffer(size,components=4,samples=samples)
        self.output = ctx.simple_framebuffer(size,components=4)
        self.empty = ctx.depth_texture((1,1))
        self.shadow = ctx.depth_texture((shadow_size,shadow_size))
        self.shadow.repeat_x = self.shadow.repeat_y = False
        self.shadow.compare_func = '<='
        self.depth = ctx.framebuffer(depth_attachment=self.shadow)
        self.field = ctx.texture(tuple(sim.CONFIG['grid_shape'][:2]),1,dtype='f4')
        self.field.repeat_x = self.field.repeat_y = False
        self.objects = load_mesh(ctx,self.program,rig,sim)
        self.setup(sim)

    def setup(self,sim):
        sun = normalize(np.array([.7,-.68,1.52]))
        origin = np.array([.08,-.05,.23])
        self.light = np.diag([1.55,1.55,-.5,1.])
        self.light[2,3] = -1.
        self.light = self.light @ view(origin+sun*2,origin)
        p = self.program
        p['field'] = 0
        p['shadow_map'] = 1
        p['sun'] = tuple(sun)
        p['centre'] = tuple(sim.CENTER)
        p['pad_size'] = tuple(sim.SIZE)
        p['pad_base'] = sim.CONFIG['block_base_m']
        self.matrix('light_vp',self.light)
        self.ctx.enable(gl.DEPTH_TEST)
        self.ctx.blend_func = gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA

    def matrix(self,name,value):
        self.program[name].write(np.ascontiguousarray(value.T,'f').tobytes())

    def poses(self,packet):
        bones,tool,tip,cam = self.rig.fk(packet['q'])
        if np.max(abs(packet['probe']-tip))>1e-6:
            raise ValueError('渲染 FK 与记录探头偏差超界')
        poses = {n:b for (n,_),b in zip(self.rig.links,bones,strict=True)}
        poses.update(tool=tool,camera=cam,body=packet['motion'] @ self.shift,base=np.eye(4))
        return poses

    def draw(self,poses,shadow=False):
        p = self.program
        p['shadow_pass'] = int(shadow)
        self.ctx.disable(gl.BLEND)
        for name,vao,color,kind in self.objects:
            if shadow and kind==1:
                continue
            if kind>=5 and not shadow:
                self.ctx.enable(gl.BLEND)
            self.matrix('model',poses[name])
            p['base_color'] = color
            p['kind'] = kind
            vao.render()

    def image(self,packet,focus,direction,distance,span):
        poses = self.poses(packet)
        self.field.write(np.ascontiguousarray(packet['surface_mm'].T*.001,'f').tobytes())
        self.field.use(0)
        self.program['tip'] = tuple(packet['probe'][:3,3])
        centre = np.array([*self.rig.kidney['block_center_xy_m'],0.,1.])
        self.program['body_center'] = tuple((poses['body'] @ centre)[:3])
        self.empty.use(1)
        self.depth.use()
        self.depth.clear(depth=1.)
        self.matrix('view_proj',self.light)
        self.draw(poses,True)
        self.shadow.use(1)
        self.frame.use()
        self.frame.clear(.10,.15,.20,1.)
        eye,proj = camera(focus,direction,distance,span,self.size[0]/self.size[1])
        self.matrix('view_proj',proj)
        self.program['eye'] = tuple(eye)
        self.draw(poses)
        self.ctx.copy_framebuffer(self.output,self.frame)
        rgb = self.output.read(components=3,alignment=1)
        return np.frombuffer(rgb,np.uint8).reshape(self.size[1],self.size[0],3)[::-1].copy()

    def close(self):
        self.ctx.release()
