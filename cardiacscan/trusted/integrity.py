"""从本地发布文件逐体素核对原生数据与标签，防止误用重建体或病例串用。"""
import argparse
import gzip
from pathlib import Path

from loguru import logger
import numpy as np

from ..common import ROOT,load,save,setup,transform
from .source import directory,sha


def check_volume(source,npy,meta,mask):
    import nibabel as nib
    image = nib.load(source)
    if (image.header.get_xyzt_units()[0]!='mm' or image.dataobj.slope!=1 or image.dataobj.inter!=0
        or list(image.shape)!=meta['shape']):
        raise ValueError('原生网格单位、维度或灰阶缩放有变动')
    arr = np.load(npy,allow_pickle=False,mmap_mode='r')
    if arr.shape!=image.shape[::-1] or arr.dtype!=np.uint8:
        raise ValueError('准备后的体数据维度或类型有变动')
    np.testing.assert_allclose(image.affine,meta['affine'],atol=1e-6)
    np.testing.assert_allclose(image.header.get_zooms(),meta['spacing_mm'],atol=1e-7)
    dtype = image.get_data_dtype()
    with gzip.open(source,'rb') as f:
        f.read(image.dataobj.offset)
        for start in range(0,len(arr),8):
            section = arr[start:start+8]
            raw = np.frombuffer(f.read(section.size*dtype.itemsize),dtype=dtype).reshape(section.shape)
            if mask:
                if not ((np.abs(raw)<1e-6)|(np.abs(raw-1)<1e-6)|(raw==255)).all():
                    raise ValueError('原始分割掩膜存在意外标签')
                raw = raw>.5
            if not np.array_equal(raw,section):
                raise ValueError(f'{source.name} 自层 {start} 与准备文件不一致')
        if f.read(1):
            raise ValueError('原始体尾部存在未解释的字节')
    return int(arr.size)


def check_case(base,case,manifest):
    data = base/'data'
    prepared = base/'prepared'/case
    meta = load(prepared/'geometry.json')
    names = [f'{case}{suffix}_ldkUS.txt' for suffix in ('','1','2')]
    names += [f'{case}_{key}US.nii.gz' for key in ('img','mask')]
    for name in names:
        if sha(data/name)!=manifest[name]['sha256'] or meta['source'][name]!=manifest[name]['sha256']:
            raise ValueError(f'发布文件摘要不一致 {name}')
    points = np.array([np.loadtxt(data/name) for name in names[:3]])
    np.testing.assert_allclose(points,meta['ras_mm'],atol=1e-7)
    np.testing.assert_allclose(points[0],points[1:].mean(0),atol=1e-6)
    np.testing.assert_allclose(transform(np.array(meta['chart_from_ras_mm']),points),meta['points_mm'],atol=1e-7)
    T = np.array(meta['native_from_chart_mm']) @ meta['chart_from_ras_mm'] @ meta['affine']
    np.testing.assert_allclose(T,np.eye(4),atol=1e-7)
    n = check_volume(data/names[3],prepared/'native.npy',meta,False)
    if n!=check_volume(data/names[4],prepared/'mask.npy',meta,True):
        raise ValueError('灰度和分割维度不同')
    hashes = {n:sha(prepared/n) for n in ('native.npy','mask.npy','geometry.json','visual_mesh.npz')}
    if hashes['visual_mesh.npz']!=load(prepared/'surface_check.json')['sha256']:
        raise ValueError('显示网格和病例不一致')
    logger.info('{} 原始与准备文件 {} 个体素逐一相同，三套标志点及变换一致',case,n)
    return dict(files=len(names),voxels=n,shape=meta['shape'],source=meta['source'],prepared=hashes)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,default=ROOT/'results/trusted/integrity.json')
    args = cli.parse_args()
    cfg = setup()
    base = directory(cfg)
    manifest = load(base/'data/manifest.json')
    if sha(cfg['lmr']/'experiments/phantom_benchmark/simulation/renal.py')!=load(base/'fem/setup.json')['source_sha']:
        raise ValueError('材料网格的来源与当前几何代码不同')
    report = {case:check_case(base,case,manifest) for case in load(base/'config.yaml')['cases']}
    save(args.out,report)
