"""Fetch official hand meshes with the vendored official downloader."""
import runpy
from common.config import PROJECT_ROOT
if __name__=='__main__':runpy.run_path(str(PROJECT_ROOT/'third_party/course/scripts/fetch_assets.py'),run_name='__main__')
