"""Download the selected policy from the private release."""
import argparse, hashlib, json, subprocess
from common.config import PROJECT_ROOT
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--repo', default='Zmdrmyvyg/6280wm_project')
    p.add_argument('--tag', default='best-2.370')
    a = p.parse_args()
    destination = PROJECT_ROOT / 'checkpoints'
    manifest = json.loads((destination / 'manifest.json').read_text())
    path = destination / 'policy.pt'
    if not path.exists():
        subprocess.run(['gh', 'release', 'download', a.tag, '--repo', a.repo,
                        '--pattern', 'policy.pt', '--dir', str(destination)], check=True)
    assert hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() == manifest['files']['policy.pt']['sha256']
    print('Selected policy verified. Other runtime assets must be supplied separately.')
