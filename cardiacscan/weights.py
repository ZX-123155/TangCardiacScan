import hashlib
import subprocess
import time


def fetch(url, path, sha=None):
    if path.is_file() and (not sha or digest(path) == sha):
        return
    tmp = path.with_suffix('.part')
    for attempt in range(4):
        res = subprocess.run(['curl', '-fsSL', '--max-time', '160', url, '-o', str(tmp)], check=False)
        if res.returncode == 0 and (not sha or digest(tmp) == sha):
            tmp.replace(path)
            return
        time.sleep(2 ** attempt)
    raise RuntimeError(f'下载或校验失败 {path.name}')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
