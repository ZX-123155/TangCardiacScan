"""从 URDF 指定的 ROS 2 UR5 可视网格读取各连杆和材质。"""
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from ..common import ROOT

COLORS = {'blau':'4797CB','verbindung':'B7C3CD','Scheibe':'32434F',
          'Rohr':'D1DBE3','SWMaterial':'48555E'}


def triangles(mesh,pose):
    from renal_sim.rig import transform
    sources = {}
    for node in mesh.findall('source'):
        stride = int(node.find('technique_common/accessor').get('stride'))
        sources['#'+node.get('id')] = np.fromstring(node.findtext('float_array'),sep=' ').reshape(-1,stride)
    for node in mesh.findall('vertices'):
        sources['#'+node.get('id')] = sources[node.find("input[@semantic='POSITION']").get('source')]
    for entry in mesh.findall('triangles'):
        keys = {q.get('semantic'):(q.get('source'),int(q.get('offset'))) for q in entry.findall('input')}
        stride = 1+max(idx for _,idx in keys.values())
        ids = np.fromstring(entry.findtext('p'),dtype=int,sep=' ').reshape(-1,stride)
        positions,i = keys['VERTEX']
        normals,j = keys['NORMAL']
        xyz = transform(pose,sources[positions][ids[:,i]])
        dirs = sources[normals][ids[:,j]] @ pose[:3,:3].T
        material = entry.get('material').split('_')[0].split('-')[0]
        yield np.c_[xyz,dirs].astype('f'),COLORS[material]


def links(rig,folder=ROOT/'local/ur5_visual'):
    from renal_sim.rig import origin
    for name,_ in rig.links:
        visual = rig.tree.find(f"link[@name='{name}']/visual")
        mount = origin(visual)
        file = folder/Path(visual.find('geometry/mesh').get('filename')).name
        root = ElementTree.parse(file).getroot()
        for node in root.iter():
            node.tag = node.tag.split('}')[-1]
        if root.findtext('asset/up_axis')!='Z_UP' or float(root.find('asset/unit').get('meter'))!=1:
            raise ValueError('可视模型单位不符')
        bounds = []
        for instance in root.findall('.//visual_scene/node'):
            pose = mount @ np.fromstring(instance.findtext('matrix'),sep=' ').reshape(4,4)
            key = instance.find('instance_geometry').get('url')[1:]
            mesh = root.find(f".//geometry[@id='{key}']/mesh")
            for data,color in triangles(mesh,pose):
                bounds.append(data[:,:3])
                yield name,data,color
        visual_xyz = np.vstack(bounds)
        actual = rig.geometry[name].reshape(-1,3)
        for op in (np.min,np.max):
            np.testing.assert_allclose(op(visual_xyz,axis=0),op(actual,axis=0),atol=.012)
