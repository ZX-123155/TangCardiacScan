from pathlib import Path
import json
import sys

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    with Path(path).open(encoding='utf8') as f:
        return yaml.safe_load(f)


def setup(path=ROOT/'config.yaml'):
    cfg = load(path)
    for key in ('lmr', 'renal'):
        cfg[key] = (ROOT/cfg[key]).resolve()
        if not cfg[key].is_dir():
            raise FileNotFoundError(cfg[key])
        sys.path.insert(0, str(cfg[key]))
    return cfg


def native(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v))


def save(path, data):
    with path.open('w', encoding='utf8') as f:
        json.dump(data, f, default=native, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def transform(t, p):
    return p @ t[:3, :3].T + t[:3, 3]


def unit(a):
    n = np.linalg.norm(a, axis=-1, keepdims=True)
    if (n < 1e-10).any() or not np.isfinite(a).all():
        raise ValueError('退化方向')
    return a / n


def simulator(cfg):
    from renal_sim.tissue import load_lmr
    return load_lmr(cfg['lmr']/'experiments/phantom_benchmark/simulation')
