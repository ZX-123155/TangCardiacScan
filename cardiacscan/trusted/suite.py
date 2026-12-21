"""在已准备的同一条曲面路径上运行连续扫查对照，只调用离线 loop。"""
import argparse
from pathlib import Path
import subprocess
import sys

from loguru import logger

from ..common import ROOT,load,save,setup
from .source import directory


def scenarios(cfg,group,axes,cases):
    options = cfg['trusted']
    default = options['case']
    last = str(options['short_lane'])
    for case in cases if group in ('cases','cases_base') else [default]:
        for axis in axes:
            common = ['--case',case,'--kidney',axis,'--motion','--force-trace','--chunk','250']
            line = ['--lanes',last,last]
            if group in ('cases','cases_base'):
                yield f'{case}_{axis}',common+line+(['--isc'] if group=='cases' else [])
            elif group in ('full','full_fixed'):
                both = common+['--lanes','1',str(cfg['path']['lanes']),'--capture']
                if group=='full_fixed':
                    yield f'full_{axis}_fixed',both+['--isc','--fixed-force']
                else:
                    yield f'full_{axis}_base',both
                    yield f'full_{axis}_isc',both+['--isc']
            elif group=='motion':
                short = [item for item in common if item!='--motion']
                short += line+['--length',str(options['short_length_mm'])]
                yield 'static_'+axis,short
                for name in cfg['motion_cases']:
                    yield name+'_'+axis,short+['--motion-case',name]
            elif group=='short':
                both = common+line+['--capture','--length',str(options['short_length_mm'])]
                yield 'adaptive_'+axis,both
                yield 'fixed_'+axis,both+['--fixed-force']
                yield 'frozen_'+axis,both+['--frozen','--unload-at',str(options['frozen_unload_s'])]


def launch(cfg,args):
    case_ids = load(directory(cfg)/'config.yaml')['cases']
    if args.cases and not set(args.cases).issubset(case_ids):
        raise ValueError('病例不在 Renal3D89 配置中')
    root = args.out.resolve()
    root.mkdir(exist_ok=True,parents=True)
    jobs = list(scenarios(cfg,args.group,args.axes,args.cases or case_ids))
    names = [name for name,_ in jobs]
    if len(set(names))!=len(jobs) or any((root/title).exists() for title in names):
        raise FileExistsError('存在同名输出，请为本轮选择新的目录')
    status = {}
    for name,opts in jobs:
        cmd = [sys.executable,'-B','-m','cardiacscan.loop','--source','trusted','--out',str(root/name),*opts]
        if args.fast:
            cmd.append('--fast')
        logger.info('开始 {}',name)
        with (root/(name+'.log')).open('w',encoding='utf8') as log:
            result = subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=False)
        status[name] = result.returncode
        logger.info('{} 退出码 {}',name,result.returncode)
    save(root/('status_'+args.group+'_'+'_'.join(args.axes)+'.json'),status)
    return int(any(status.values()))


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('group',choices=['short','full','full_fixed','cases','cases_base','motion'])
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--axes',nargs='+',choices=['long','transverse'],default=['long','transverse'])
    cli.add_argument('--cases',nargs='+')
    cli.add_argument('--fast',action='store_true')
    args = cli.parse_args()
    if args.cases and args.group not in ('cases','cases_base'):
        cli.error('--cases 仅适用于病例组')
    raise SystemExit(launch(setup(),args))
