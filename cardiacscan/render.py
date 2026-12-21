"""输出无叠字的仿真照片、同步监视截图和 H.264 视频。"""
import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import time

from loguru import logger
import numpy as np

from .common import ROOT,save,setup


CREDIT = ('IRCAD France TRUSTED, Ndzimbong et al., Scientific Data 12, 615 (2025), '
          'https://doi.org/10.1038/s41597-025-04467-1, CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. '
          'Modified: registration, deformation, B-mode reslicing, fixed display window and simulation rendering.')


def contact_indices(rec):
    if not rec.total or not rec.info['released'] or not rec.info['reached']:
        raise ValueError('完整回放需要已到终点并卸载的采集')
    starts,ends = [],[]
    for part in range((rec.total-1)//rec.chunk+1):
        with np.load(rec.folder/f'frames/{part:04d}.npz',allow_pickle=False) as f:
            follow = np.flatnonzero(f['stage']=='follow')
            if follow.size:
                starts.append(f['index'][follow[0]])
                ends.append(f['index'][follow[-1]])
    return int(min(starts)),int(max(ends))


def recorded_follow(rec,fps,speed):
    """采集仍在写盘时，只消费已封口的块，收到退出阶段后结束。"""
    stride = rec.hz*speed/fps
    if stride!=int(stride) or stride<1:
        raise ValueError('流式回放需要整数采样步长')
    first = last = sent = None
    folder = rec.folder/'frames'
    for group in range(10000):
        deadline = time.monotonic()+240
        while not (folder/f'{group+1:04d}.npz').is_file() and not (rec.folder/'summary.json').is_file():
            if time.monotonic()>=deadline:
                raise TimeoutError('超过四分钟未收到下一块')
            time.sleep(1.)
        if not (folder/f'{group:04d}.npz').is_file():
            raise ValueError('采集提前中断')
        data = rec.block(group)
        for index,stage in zip(data['index'],data['stage'],strict=True):
            if stage=='follow':
                if first is None:
                    first = int(index)
                last = int(index)
                if (last-first)%int(stride)==0:
                    sent = last
                    yield last
            elif first is not None:
                if last!=sent:
                    yield last
                return
    raise RuntimeError('未找到扫查结束标志')


def video_indices(rec,args):
    if args.follow_recording:
        return recorded_follow(rec,args.fps,args.speed)
    if args.all_phases:
        if not rec.total or not rec.info['reached'] or not rec.info['released']:
            raise ValueError('全流程需要完成接触和卸载的采集')
        last = rec.total
        start,stop = 1/rec.hz,last/rec.hz
    elif args.start is None:
        first,last = contact_indices(rec)
        start,stop = first/rec.hz,last/rec.hz
    else:
        if not args.duration:
            raise ValueError('自定义起点需指定长度')
        start,stop = args.start,args.start+args.duration
    ids = rec.selection(start,stop,args.fps,args.speed)
    if args.start is None and ids[-1]!=last:
        ids = np.append(ids,last)
    return ids


def ffmpeg_command(args,tmp):
    ffmpeg = shutil.which(args.ffmpeg)
    if not ffmpeg:
        raise FileNotFoundError('需要支持 H.264 的 FFmpeg')
    params = ['-c:v',args.codec]
    if args.codec=='libx264':
        params += ['-preset','fast','-crf',str(args.quality),'-threads',str(args.threads)]
    else:
        params += ['-preset','p5','-rc','vbr','-cq',str(args.quality),'-b:v','0']
    if getattr(args,'trusted',False):
        params += ['-metadata','comment='+CREDIT]
    return [ffmpeg,'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080',
            '-r',str(args.fps),'-i','pipe:0','-an','-vf','scale=out_color_matrix=bt709:flags=bicubic',
            *params,'-g',str(2*args.fps),'-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries',
            'bt709','-color_trc','bt709','-movflags','+faststart',str(tmp)]


def movie(view,args):
    selection = video_indices(view.rec,args)
    count = len(selection) if not args.follow_recording else "…"
    ids = []
    tmp = args.out.with_suffix('.part.mp4')
    index_file = args.out.with_suffix('.frames.csv')
    with subprocess.Popen(ffmpeg_command(args,tmp),stdin=subprocess.PIPE) as proc:
        with proc.stdin as stream,index_file.open('w',newline='',encoding='utf8') as f:
            rows = csv.writer(f)
            rows.writerow('number playback_s index tick source_s arc_mm force_n angle_deg'.split())
            for j,key in enumerate(selection):
                ids.append(int(key))
                r = view.rec.packet(int(key))
                im = view.screen(int(key),args.speed,args.gain)
                stream.write(im.tobytes())
                rows.writerow([j,j/args.fps,int(key),r['tick'],r['time'],r['arc_mm'],r['force_n'],r['angle']])
                if j%250==0:
                    logger.info('渲染 {}，{}/{} 帧，弧长 {:.2f} mm',args.out.name,j+1,count,r['arc_mm'])
        if proc.wait():
            raise RuntimeError('FFmpeg 编码失败')
    tmp.replace(args.out)
    return dict(frames=len(ids),fps=args.fps,speed=args.speed,duration_s=len(ids)/args.fps,
                first=int(ids[0]),last=int(ids[-1]),codec=args.codec,display_gain=args.gain,all_phases=args.all_phases)


def run(args):
    from .visual.display import Display
    from .visual.layout import SCENE
    cfg = setup(args.config)
    pic = args.mode in ('photo','section')
    size = (2880,1800) if pic else SCENE
    view = Display(cfg,args.run,args.route,size)
    args.trusted = bool(view.rec.native)
    if args.gain is None:
        args.gain = 1. if args.trusted else 1.7
    args.out.parent.mkdir(exist_ok=True,parents=True)
    try:
        if args.native_hd and not args.trusted:
            raise ValueError('只有 TRUSTED 能用同位姿原生高清重切')
        view.rec.hd = args.native_hd
        view.rec.hd_timeout = args.hd_timeout
        if args.mode=='video':
            info = movie(view,args)
        else:
            index = round(args.at*view.rec.hz)
            r = view.rec.packet(index)
            if args.mode=='section':
                img = view.section(index)
            else:
                img = view.photo(index) if pic else view.screen(index,0,args.gain)
            from PIL.PngImagePlugin import PngInfo
            provenance = PngInfo()
            if view.rec.native:
                provenance.add_text('Source',CREDIT)
                if args.mode=='section':
                    provenance.add_text('View','Detail view. Probe, deformed FE cells, B-mode and segmentation. '
                                        'Illustrative colors. Robot links omitted from the close-up.')
                provenance.add_text('Frame',f"{view.rec.native['case']} / {view.rec.task} / {index} / {r['time']} s")
            img.save(args.out,pnginfo=provenance)
            info = dict(index=index,tick=r['tick'],t=r['time'],force_n=r['force_n'],arc_mm=r['arc_mm'],
                        coverage=r['coverage'],display_gain=None if pic else args.gain)
            if args.mode=='section':
                info.update(depth_mm=r['depth_mm'],contact_load_n=r['fem_force_n'],
                            mesh='deformed element intersections',color='illustrative')
        info.update(output=args.out.name,task=view.rec.task,gpu=view.renderer,mode=args.mode,
                    **view.rec.display_meta())
        save(args.out.with_suffix('.json'),info)
        logger.info('已完成 {}',info)
    finally:
        view.close()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('mode',choices=['photo','frame','video','section'])
    cli.add_argument('--run',type=Path,required=True)
    cli.add_argument('--route',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    cli.add_argument('--at',type=float,default=72.)
    cli.add_argument('--start',type=float)
    cli.add_argument('--follow-recording',action='store_true')
    cli.add_argument('--all-phases',action='store_true',help='含接近、接触、扫查、卸载与完成阶段')
    cli.add_argument('--duration',type=float)
    cli.add_argument('--speed',type=float,default=8.)
    cli.add_argument('--gain',type=float)
    cli.add_argument('--native-hd',action='store_true',help='读取已复核的同位姿 448 px 切片')
    cli.add_argument('--hd-timeout',type=float,default=0.,help='并行重切时，等待下一高清帧的最大秒数')
    cli.add_argument('--fps',type=int,default=25)
    cli.add_argument('--ffmpeg',default='ffmpeg')
    cli.add_argument('--codec',choices=['libx264','h264_nvenc'],default='libx264')
    cli.add_argument('--quality',type=int,default=17)
    cli.add_argument('--threads',type=int,default=3)
    args = cli.parse_args()
    if args.fps<=0 or args.speed<=0 or (args.gain is not None and args.gain<=0) or args.threads<=0:
        cli.error('帧率、倍率、显示增益和线程数必须为正')
    if args.mode=='section':
        args.native_hd = True
    if not np.isfinite(args.hd_timeout) or args.hd_timeout<0 or (args.hd_timeout and not args.native_hd):
        cli.error('高清帧等待时间应为非负有限秒数，等待须同时启用 --native-hd')
    if args.all_phases and (args.mode!='video' or args.follow_recording or args.start is not None or args.duration is not None):
        cli.error('全流程只能回放已完成的整段采集')
    if args.follow_recording and (args.start is not None or args.duration is not None):
        cli.error('流式回放只支持完整跟随区间')
    if args.out.exists():
        cli.error('文件已存在，请指定新文件名')
    if args.out.suffix.lower()!=('.mp4' if args.mode=='video' else '.png'):
        cli.error('视频使用 MP4，单帧使用 PNG')
    run(args)


if __name__=='__main__':
    main()
