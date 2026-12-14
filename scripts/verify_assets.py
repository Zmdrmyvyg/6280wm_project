import hashlib,json
from pathlib import Path
from common.config import PROJECT_ROOT

def verify():
    manifest=json.loads((PROJECT_ROOT/'checkpoints/manifest.json').read_text())
    for name,item in manifest['files'].items():
        path=PROJECT_ROOT/'checkpoints'/name
        if not path.exists():raise FileNotFoundError(f'Missing {path}. Download the private release assets first.')
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        assert h.hexdigest()==item['sha256'],f'Wrong checkpoint: {name}'
    return manifest
if __name__=='__main__':print(json.dumps(verify(),indent=2))
