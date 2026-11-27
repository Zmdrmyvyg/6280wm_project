"""Pinned inputs for dual-view active dynamics learning;no benchmark data training."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(os.environ.get('STACK_ROOT','/work1/proj_nfigueroa/zmhuang/cis6280'))
RUN=ROOT/'runs/active_wm_20261125'
BASE=ROOT/'runs/box_count_mpc_20261125'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.partial');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)


def check_sources():
    info=json.loads((RUN/'manifest.json').read_text())
    for name,digest in info['source_hashes'].items():assert sha(Path(__file__).parent/name)==digest,name
    assert sha(BASE/'manifest.json')==info['base_manifest_sha256']
    for name,digest in info['files'].items():assert sha(BASE/'snapshots'/name)==digest,name
    for name,digest in info['external_source_hashes'].items():assert sha(ROOT/name)==digest,name
    return info


def index():return json.loads((ROOT/'dataset/derived/jepa-cache-4cube-20k/index.json').read_text())
