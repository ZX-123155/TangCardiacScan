"""按预先定义的单一因素切换生成离线对照，并对已有运行做完整性核验。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from loguru import logger

from .common import ROOT, save
from .evaluate import evaluate


def cases(group,plans):
    for task in ('long','transverse'):
        base = ['--kidney',task,'--icp']
        small = base+['--lanes','8','8','--length','24']
        dynamic = small+['--motion']
        full = base+['--lanes','1','8']
        if group=='movement':
            yield task+'_frozen',dynamic+['--frozen','--unload-at','98']
            yield task+'_live',dynamic
            yield task+'_isc',dynamic+['--isc']
        elif group=='force':
            yield 'adaptive_'+task,dynamic+['--force-trace']
            yield 'fixed_'+task,dynamic+['--force-trace','--fixed-force']
        elif group in ('full','moving'):
            if group=='moving':
                full += ['--motion']
            yield f'{group}_{task}_base',full
            yield f'{group}_{task}_isc',full+['--isc']
        elif group in ('central','halves'):
            yield group+'_'+task,full+['--motion','--isc','--rule',group]
        elif group=='stress':
            route = plans/(task+'_stress.npz')
            yield 'stress_'+task,dynamic+['--isc','--route',str(route)]
        elif group=='bounds' and task=='long':
            for scenario in ('small','yaw'):
                yield 'bounds_'+scenario,small+['--motion-case',scenario]


def run_one(cfg,plans,folder,entry):
    name,args = entry
    cmd = [sys.executable,'-B','-m','cardiacscan.loop','--source','usforce','--config',str(cfg),'--out',str(folder/name)]
    if '--route' not in args:
        cmd.extend(['--route',str(plans/(args[1]+'.npz'))])
    with (folder/(name+'.log')).open('w',encoding='utf8') as stream:
        result = subprocess.run(cmd+args,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=False)
    logger.info('{} 结束，进程状态 {}',name,result.returncode)
    return result.returncode


def check_run(folder,name,args):
    path = folder/name
    with (path/'summary.json').open(encoding='utf8') as f:
        record = json.load(f)
    options = record['options']
    expected = {'kidney':args[1],'icp':True,'raw':False,
                'motion':'--motion' in args or '--motion-case' in args,
                'frozen':'--frozen' in args,'isc':'--isc' in args}
    start = args.index('--lanes')
    expected['lanes'] = [int(n) for n in args[start+1:start+3]]
    expected['length'] = 24. if '--length' in args else None
    if '--rule' in args:
        expected['rule'] = args[args.index('--rule')+1]
    if '--motion-case' in args:
        expected['motion_case'] = args[args.index('--motion-case')+1]
    if options.get('fixed_force',False)!=('--fixed-force' in args):
        raise ValueError(f'{name} 力控条件不符')
    if '--force-trace' in args:
        enabled = record['force_control']['beta_per_m'] is not None
        if enabled==options['fixed_force'] or not options.get('force_trace'):
            raise ValueError(f'{name} 调力配置不符')
    if any(options.get(k)!=v for k,v in expected.items()):
        raise ValueError(f'{name} 工况不符')
    if not record['released'] or record['reached']==expected['frozen']:
        raise ValueError(f'{name} 终点或卸载异常')
    if record['vision_after_contact']==expected['frozen']:
        raise ValueError(f'{name} 配置未生效')
    result = evaluate(path)
    t = result['time']
    if expected['frozen'] and t['reference_frames']!=1:
        raise ValueError(f'{name} 冻结期间参考仍然变化')
    if not expected['frozen'] and t['reference_frames']!=t['depth_frames']:
        raise ValueError(f'{name} 跟随期参考与采集帧数不符')
    if not expected['isc'] and result['image']['abs_steer_deg']>0:
        raise ValueError(f'{name} 基线出现图像控制转角')
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('group',choices=['movement','full','moving','stress','bounds','halves','central','force'])
    cli.add_argument('--folder',type=Path,required=True)
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    cli.add_argument('--plans',type=Path,default=ROOT/'results/renal')
    cli.add_argument('--jobs',type=int,default=1)
    cli.add_argument('--check-only',action='store_true')
    args = cli.parse_args()
    folder = args.folder.resolve()
    plans = args.plans.resolve()
    entries = list(cases(args.group,plans))
    if not args.check_only:
        folder.mkdir(parents=True,exist_ok=False)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [pool.submit(run_one,args.config.resolve(),plans,folder,e) for e in entries]
            codes = [job.result() for job in jobs]
        if any(codes):
            raise RuntimeError(f'运行异常，逐组检查日志 {codes}')
    scores = {name:check_run(folder,name,params) for name,params in entries}
    out = folder/(args.group+'.json')
    save(out,scores)
    logger.info('{} 组完成核验，结果 {}',len(scores),out)


if __name__=='__main__':
    main()
