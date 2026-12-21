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


def load_mesh(ctx,program,rig,sim,native):
    parts = []
    for item in assembly(rig,sim,native):
        data = ctx.buffer(item.mesh.tobytes())
        attrs = [(data,'3f 3f','in_pos','in_normal')]
        if native and 4<=item.kind<=6:
            uvw = ctx.buffer(native.uvw(item.mesh[:,:3]).tobytes())
            attrs.append((uvw,'3f','in_grid'))
        vao = ctx.vertex_array(program,attrs)
        rgb = tuple(x/255 for x in bytes.fromhex(item.color))
        parts.append((item.parent,vao,rgb,item.kind))
    return parts


class Scene:
    def __init__(self,rig,sim,ctrl,size,samples=4,shadow_size=2048,*,native=None):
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
        self.native = native
        self.program['native_volume'] = int(native is not None)
        self.program['fan_echo'] = 4
        self.program['section'] = 0
        self.program['material'] = 2
        self.program['displacement'] = 3
        if native:
            from .native import volume_bytes
            size3d = native.nodes.shape[:3]
            beam = native.beam
            shape = (beam['image_px'],)*2
            self.echo = ctx.texture(shape,1,dtype='f1')
            self.echo.repeat_x = self.echo.repeat_y = False
            self.program['fan_size'] = (beam['width_mm']*.001,beam['depth_mm']*.001)
            self.material = ctx.texture3d(size3d,3,volume_bytes(native.nodes),dtype='f4')
            self.offset = ctx.texture3d(size3d,3,dtype='f4')
            for tex in (self.material,self.offset):
                tex.repeat_x = tex.repeat_y = tex.repeat_z = False
                tex.filter = gl.LINEAR,gl.LINEAR
        self.objects = load_mesh(ctx,self.program,rig,sim,native)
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
        if self.native:
            from ..trusted.source import ACOUSTIC
            poses['acoustic'] = tip @ ACOUSTIC
            restored = poses['body'] @ packet['acoustic']
            if np.max(abs(poses['acoustic']-restored))>1e-6:
                raise ValueError('接触声窗与超声切片位姿不符')
        return poses

    def draw(self,poses,shadow=False,section=False):
        p = self.program
        p['shadow_pass'] = int(shadow)
        p['section'] = int(section)
        self.ctx.disable(gl.BLEND)
        for name,vao,color,kind in self.objects:
            if (shadow and kind in (1,8)) or (kind in (7,8) and not section):
                continue
            if kind>=5 and not shadow:
                self.ctx.enable(gl.BLEND)
            self.matrix('model',poses[name])
            p['base_color'] = color
            p['kind'] = kind
            if kind==8:
                self.frame.depth_mask = False
            vao.render()
            if kind==8:
                self.frame.depth_mask = True

    def cutaway(self,packet,pixels,settings):
        from .section import cut_cells
        if not self.native or self.objects[-1][-1]!=7:
            raise ValueError('剖面特写需要原生体和声束平面')
        faces = cut_cells(self.native.nodes+packet['u_m'],packet['acoustic'])
        buf = self.ctx.buffer(faces.tobytes())
        vao = self.ctx.vertex_array(self.program,[(buf,'3f 1f','in_pos','in_normal')])
        standard = self.echo
        self.echo = self.ctx.texture(pixels.shape[::-1],1,dtype='f1')
        self.echo.repeat_x = self.echo.repeat_y = False
        # 局部剖面只显示探头组件、仿体与台面，避免近景被 UR5 基座遮挡。
        original = self.objects
        self.objects = [o for o in original if o[0] in ('body','acoustic','tool','camera') or o[3]==1]
        self.objects.insert(-1,('acoustic',vao,(1.,1.,1.),8))
        try:
            return self.image(dict(packet,bmode=pixels),*settings,section=True)
        finally:
            self.objects = original
            self.echo.release()
            self.echo = standard
            vao.release()
            buf.release()

    def image(self,packet,focus,direction,distance,span,*,section=False):
        poses = self.poses(packet)
        if self.native:
            from .native import volume_bytes
            self.offset.write(volume_bytes(packet['u_m']))
            if section:
                self.echo.write(packet['bmode'].tobytes())
                self.echo.use(4)
                self.matrix('in_probe',np.linalg.inv(poses['acoustic']))
            self.material.use(2)
            self.offset.use(3)
        else:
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
        self.draw(poses,section=section and self.native is not None)
        self.ctx.copy_framebuffer(self.output,self.frame)
        rgb = self.output.read(components=3,alignment=1)
        return np.frombuffer(rgb,np.uint8).reshape(self.size[1],self.size[0],3)[::-1].copy()

    def close(self):
        self.ctx.release()
