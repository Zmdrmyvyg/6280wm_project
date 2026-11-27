from pathlib import Path
import os
import yaml
from functools import lru_cache
PROJECT_ROOT=Path(__file__).resolve().parents[1]
@lru_cache(maxsize=16)
def load_config(name):
    directory=Path(os.environ.get('WM_CONFIG_DIR',PROJECT_ROOT/'configs'))
    with (directory/(name+'.yaml')).open() as f:return yaml.safe_load(f)
def add_course_path():
    import sys
    p=str(PROJECT_ROOT/'third_party/course')
    if p not in sys.path:sys.path.insert(0,p)
