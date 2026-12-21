"""回读视频和帧索引，对照采集包、反馈关节、有效灰度和三路时间戳。"""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import json
import shutil
import subprocess

from loguru import logger
import numpy as np
from scipy.spatial.transform import Rotation

from .common import ROOT,save,setup
from .evaluate import HZ,table
from .visual.recording import Recording


def verify_fk(rig,block):
    """用同级工程的 URDF 链整块推算，独立复核 Pinocchio FK。"""
    q = block['q']
    m = np.repeat(np.eye(4)[None],len(q),axis=0)
    m = m @ rig.links[0][1]
    joint = np.repeat(np.eye(4)[None],len(q),axis=0)
    for (_,mount),col in zip(rig.links[1:],q.T,strict=True):
        joint[:,:3,:3] = Rotation.from_euler('z',col).as_matrix()
        m = m @ mount @ joint
    reference = m @ rig.tool @ rig.mount
    diff = float(np.max(abs(reference-block['probe'])))
    if diff > 1e-6:
        raise ValueError('URDF 链与控制记录不一致')
    return diff


def check_control_frame(block,servo,hz):
    """采集必须使用该编号首次可用的伺服拍，并保留当拍的目标力与运动补偿状态。"""
    expected = (block['index']*HZ+hz-1)//hz
    np.testing.assert_array_equal(block['tick'],expected)
    j = expected-1
    np.testing.assert_array_equal(block['stage']=='follow',servo['stage'][j])
    np.testing.assert_array_equal(block['tracking'],servo['compensating'][j])
    np.testing.assert_allclose(block['target_n'],servo['target_n'][j],rtol=0,atol=1e-10)


def check_block(b,rec,s,im,offset):
    idx = b['index']
    np.testing.assert_array_equal(idx,np.arange(offset+1,offset+1+len(idx)))
    check_control_frame(b,s,rec.hz)
    j = b['tick']-1
    for k,col in [('arc_mm','arc_mm'),('force_n','force_n'),('angle','steer_deg'),('rtde','rtde_s'),
                  ('reference','reference_s'),('rgbd','rgbd_s'),('sample','force_source_s')]:
        np.testing.assert_allclose(b[k],s[col][j],rtol=0,atol=1e-10)
    actual = np.stack([s[c][j] for c in ('x_m','y_m','z_m')],axis=1)
    np.testing.assert_allclose(b['probe'][:,:3,3],actual,rtol=0,atol=1e-10)
    mask = (im['frame']>=idx[0])&(im['frame']<=idx[-1])
    rows = im['frame'][mask].astype(int)-idx[0]
    np.testing.assert_array_equal(im['tick'][mask],b['tick'][rows])
    if np.any(b['bmode'][b['support']==0]):
        raise ValueError('无覆盖位置包含亮度')
    valid = b['support'][rows][:,rec.roi]>0
    gray = b['bmode'][rows][:,rec.roi].sum(1)/np.maximum(valid.sum(1),1)/255
    np.testing.assert_allclose(gray,im['gray'][mask],atol=1e-10)
    np.testing.assert_allclose(valid.mean(1),im['box_coverage'][mask],atol=1e-10)
    return len(rows)


def check_native(block,rec,wrench):
    from .trusted.source import ACOUSTIC
    ctrl = rec.info['config']
    mount = np.eye(4)
    mount[:3,3] = np.array(ctrl['phantom_shift_mm'])*.001
    expected = block['probe'] @ ACOUSTIC
    actual = block['motion'] @ mount @ block['acoustic']
    np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=0)
    u = block['u_m']
    if not np.isfinite(u).all() or np.any(u[:,:,:,0,:]) or np.any(block['min_j']<=0.):
        raise ValueError('三维位移、单元或基底不符')
    if np.any(block['bmode'][block['fem_force_n']<=0.]):
        raise ValueError('未耦合时出现回声')
    if wrench is not None:
        indices = block['tick']*ctrl['force_hz']//125-1
        np.testing.assert_allclose(wrench[indices,6],block['fem_force_n'],atol=1e-10,rtol=0)
        np.testing.assert_allclose(wrench[indices,7],block['depth_mm'],atol=1e-10,rtol=0)
        np.testing.assert_array_equal(np.any(u!=0,axis=(1,2,3,4)),wrench[indices,7]>0)
    return float(np.max(abs(expected-actual)))


def check_recording(rec,cfg):
    from renal_sim.io import config
    from renal_sim.rig import Rig
    rig = Rig(cfg['lmr'],config())
    if not rec.total or not rec.info['released']:
        raise ValueError('该录制尚未完整结束')
    s = table(rec.folder/'servo.csv')
    im = table(rec.folder/'images.csv',images=True)
    frames,matched,diff = 0,0,0.
    error,wrench = 0.,None
    if rec.native and rec.info.get('wrench_fields'):
        from .trusted.wrench import samples
        wrench = samples(rec.folder,rec.info)
    for k in range((rec.total-1)//rec.chunk+1):
        block = rec.block(k)
        matched += check_block(block,rec,s,im,frames)
        if rec.native:
            error = max(error,check_native(block,rec,wrench))
        diff = max(diff,verify_fk(rig,block))
        frames += len(block['tick'])
    if not (frames==rec.total==rec.info['steps']*rec.hz//125 and matched==len(im['frame'])):
        raise ValueError('采集帧不完整')
    result = dict(frames=frames,ultrasound_in_contact=matched,max_fk_element_error=diff,
                  missing=0,reached=rec.info['reached'],released=rec.info['released'])
    if rec.native:
        result.update(max_acoustic_error=error,wrench_matched=wrench is not None,control_matched=True)
    return result


def check_photo(path,rec):
    """同步照核对未叠字的灰度区，场景和局部照另外核对绑定的曝光与力包。"""
    import cv2
    from PIL import Image
    from .render import CREDIT
    with path.with_suffix('.json').open(encoding='utf8') as f:
        meta = json.load(f)
    rec.hd = meta.get('native_hd',False)
    mode,index = meta['mode'],meta['index']
    if mode not in ('frame','photo','section') or meta['task']!=rec.task or meta['output']!=path.name:
        raise ValueError('照片任务、类型或文件名不符')
    if not rec.native or any(meta.get(k)!=v for k,v in rec.display_meta().items()):
        raise ValueError('照片病例或声束分辨率不符')
    r = rec.packet(index)
    for k in ('tick','force_n','arc_mm','coverage'):
        np.testing.assert_allclose(r[k],meta[k],rtol=0,atol=1e-10)
    if r['time']!=meta['t']:
        raise ValueError('照片曝光时间不符')
    stamp = f"{rec.native['case']} / {rec.task} / {index} / {r['time']} s"
    result = dict(index=index,tick=int(r['tick']),source_s=r['time'],mode=mode)
    with Image.open(path) as img:
        img.load()
        size = (1920,1080) if mode=='frame' else (2880,1800)
        if img.size!=size or img.format!='PNG' or img.info.get('Frame')!=stamp or img.info.get('Source')!=CREDIT:
            raise ValueError('尺寸、PNG 标记或数据署名有误')
        if mode=='section':
            np.testing.assert_allclose([r['depth_mm'],r['fem_force_n']],
                                       [meta['depth_mm'],meta['contact_load_n']],rtol=0,atol=1e-10)
        if mode=='frame':
            x,y,w,h = rec.image_box(1271,190,562)
            target = cv2.resize(rec.display(r,meta['display_gain']),(w,h))
            # 最右 21 列有图内深度刻度。
            actual = np.asarray(img.convert('RGB'))[y:y+h,x:x+w-21,:]
            np.testing.assert_array_equal(actual,np.repeat(target[:,:-21,None],3,axis=2))
            result['exact_pixels'] = h*(w-21)
    return result


def video_stream(path):
    cmd = [shutil.which('ffprobe'),'-v','error','-select_streams','v:0','-show_entries',
           'stream=codec_name,nb_frames,width,height,pix_fmt,avg_frame_rate,duration','-of','json',str(path)]
    stream = json.loads(subprocess.check_output(cmd))['streams'][0]
    if (stream['codec_name'],stream['width'],stream['height'],stream['pix_fmt'])!=('h264',1920,1080,'yuv420p'):
        raise ValueError('编码信息不符')
    return stream


def check_frame_ledger(path,rec,meta):
    with path.with_suffix('.frames.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    idx = np.array([int(r['index']) for r in rows])
    if n<2 or idx[0]!=meta['first'] or idx[-1]!=meta['last'] or (np.diff(idx)<=0).any():
        raise ValueError('视频索引损坏')
    step = rec.hz*meta['speed']/meta['fps']
    if idx[-1]-idx[-2]>np.ceil(step) or np.max(abs(idx[:-1]-idx[0]-np.arange(n-1)*step))>.5001:
        raise ValueError('速度与索引不符')
    for j,row in enumerate(rows):
        current = rec.packet(int(idx[j]))
        expected = [j,j/meta['fps'],current['tick'],current['time'],current['arc_mm'],
                    current['force_n'],current['angle']]
        given = [float(row[k]) for k in ('number','playback_s','tick','source_s','arc_mm','force_n','angle_deg')]
        if not np.isfinite(given).all() or np.max(np.abs(np.subtract(given,expected)))>1e-8:
            raise ValueError(f'第 {j} 帧与记录不符')
    return idx


def decode_samples(path,indices,rec,meta,interval,box=(1271,190,562)):
    # 解码全片，等间隔从视频裁出真实 B 模窗。容许 YUV420P、重采样与压缩引入的小偏差。
    sample = np.unique(np.r_[np.arange(0,len(indices),interval),len(indices)-1])
    # 等距点加末帧。逐项相加会在长片段触发 FFmpeg 的表达式解析深度上限。
    rule = f'not(mod(n,{interval}))+eq(n,{len(indices)-1})'
    import cv2
    rec.hd = meta.get('native_hd',False)
    if rec.native and any(meta.get(k)!=v for k,v in rec.display_meta().items()):
        raise ValueError('视频病例、显示窗或分辨率与重放配置不符')
    x,y,width,height = rec.image_box(*box)
    vf = f"select='{rule}',crop={width}:{height}:{x}:{y}:exact=1,format=gray"
    cmd = [shutil.which('ffmpeg'),'-v','error','-xerror','-threads','3','-i',str(path),
           '-vf',vf,'-fps_mode','passthrough','-f','rawvideo','-']
    err = []
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as process:
        with process.stdout as stream:
            for j in sample:
                packet = rec.packet(int(indices[j]))
                target = cv2.resize(rec.display(packet,meta['display_gain']),(width,height)).astype(float)
                pixels = stream.read(target.size)
                if len(pixels)!=target.size:
                    raise ValueError(f'视频在第 {j} 帧提前结束')
                im = np.frombuffer(pixels, np.uint8).reshape(target.shape)
                err.append(np.mean(abs(im-target)))
            if stream.read(1):
                raise ValueError('视频出现额外解码帧')
        if process.wait():
            raise ValueError('解码进程报告异常')
    return dict(samples=len(err),mae_gray=float(np.mean(err)),max_frame_mae=float(max(err)),
                worst_frame=int(sample[np.argmax(err)]))


def check_video(path,rec,interval,full=False):
    stream = video_stream(path)
    with path.with_suffix('.json').open(encoding='utf8') as f:
        meta = json.load(f)
    if meta['task']!=rec.task or abs(float(stream['duration'])-meta['duration_s'])>.001:
        raise ValueError('片长或任务标签不符')
    indices = check_frame_ledger(path,rec,meta)
    if Fraction(stream['avg_frame_rate'])!=meta['fps']:
        raise ValueError('播放帧率与台账不符')
    if meta.get('all_phases') and (indices[0]!=1 or indices[-1]!=rec.total):
        raise ValueError('全流程缺少初始或结束帧')
    if full:
        from .render import contact_indices
        if contact_indices(rec)!=(indices[0],indices[-1]):
            raise ValueError('未覆盖完整扫查区间')
    if int(stream['nb_frames'])!=len(indices) or meta['frames']!=len(indices):
        raise ValueError('解码帧数与索引不符')
    return dict(stream=stream,frames=len(indices),first=int(indices[0]),last=int(indices[-1]),
                **decode_samples(path,indices,rec,meta,interval))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,required=True)
    cli.add_argument('--route',type=Path,required=True)
    cli.add_argument('--recording',action='store_true')
    cli.add_argument('--full-follow',action='store_true',help='另核对每段影片的首末跟随帧')
    cli.add_argument('--video',type=Path,nargs='+',default=[])
    cli.add_argument('--photo',type=Path,nargs='+',default=[],help='核对 TRUSTED 场景、同步照和剖面照')
    cli.add_argument('--interval',type=int,default=125)
    cli.add_argument('--max-mae',type=float,default=3.)
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    cli.add_argument('--out',type=Path,required=True)
    args = cli.parse_args()
    if args.interval<1 or args.max_mae<=0:
        cli.error('抽样间隔和误差阈值必须为正')
    if not (args.recording or args.video or args.photo):
        cli.error('请指定采集核对、视频或照片文件')
    cfg = setup(args.config)
    rec = Recording(args.run,cfg,args.route)
    report = {}
    if args.recording:
        report['recording'] = check_recording(rec,cfg)
    for photo in args.photo:
        report[photo.name] = check_photo(photo,rec)
    for video in args.video:
        report[video.name] = check_video(video,rec,args.interval,args.full_follow)
        if report[video.name]['max_frame_mae']>args.max_mae:
            raise ValueError(f'视频灰度偏差过大 {report[video.name]}')
    save(args.out,report)
    logger.info('同步证据核验通过 {}',report)


if __name__=='__main__':
    main()
