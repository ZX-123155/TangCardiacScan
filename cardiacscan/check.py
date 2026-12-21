"""只校验离线依赖、记录和数据。不会构造硬件对象。"""
import argparse
from pathlib import Path
import sys

from loguru import logger
import numpy as np

from .common import ROOT, setup, load, simulator, save


def control(cfg):
    import cv2
    import open3d
    import pinocchio
    import ruckig
    from tools.vision_recon.phantom_contact_follow import ContactLimits,ContactServoSession
    from tools.vision_recon import phantom_contact_follow as real
    from .live import session_class
    records = cfg['lmr']/'records'
    profile = load(records/'phantom_follow_profile_001.yaml')
    limits = ContactLimits.from_profile(profile)
    if not limits.uses_vision_after_contact(scan=True) or limits.uses_vision_after_contact(scan=False):
        raise ValueError('现场配置要求连续双点在线、单点固定')
    if not issubclass(session_class(),ContactServoSession):
        raise ValueError('控制器来源不正确')
    for p in (records/profile['calibrated_urdf'],records/'vision_tracking.local.yaml'):
        if not p.is_file():
            raise FileNotFoundError(p)
    return dict(opencv=cv2.__version__,pinocchio=pinocchio.__version__,open3d=open3d.__version__,
                ruckig=getattr(ruckig,'__version__','present'),scan_live=True,single_live=False,
                translation_mm=1000*real.SCAN_STATIC_DEADBAND_M,rotation_deg=real.SCAN_STATIC_DEADBAND_DEG,
                frames=real.SCAN_MOTION_CONFIRM_FRAMES)


def main():
    import scipy
    import loguru
    import yaml
    cli = argparse.ArgumentParser()
    cli.add_argument('--config',type=Path,default=ROOT/'config.yaml')
    cli.add_argument('--mode',choices=['control','data'],required=True)
    cli.add_argument('--out',type=Path)
    args = cli.parse_args()
    cfg = setup(args.config)
    a = np.ones((30,30))
    np.testing.assert_array_equal(a @ a,30*a)
    info = dict(python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                yaml=yaml.__version__,loguru=loguru.__version__,mode=args.mode)
    sim = simulator(cfg)
    if not np.isfinite(sim.surface(*sim.CENTER)):
        raise ValueError('体模曲面无效')
    if args.mode=='control':
        info.update(control(cfg))
    else:
        import cv2
        import nibabel
        info.update(opencv=cv2.__version__,nibabel=nibabel.__version__)
        manifest = load(cfg['renal']/'data/USForce/index.json')
        info['revision'] = manifest['revision']
    from renal_sim.imaging import Volume
    from renal_sim.io import config
    for task in ('long','transverse'):
        volume = Volume(cfg['renal']/'data'/(task+'.npz'),config(),task)
        if volume.data.shape!=volume.support.shape or not volume.support.any():
            raise ValueError('支持域或灰度异常')
        info[task] = dict(size=volume.data.shape,mask=bool(volume.mask.size))
    logger.info('环境与数据核对完成 {}',info)
    if args.out:
        args.out.parent.mkdir(exist_ok=True,parents=True)
        save(args.out,info)


if __name__=='__main__':
    main()
