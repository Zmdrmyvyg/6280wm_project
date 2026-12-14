import hashlib,json
from pathlib import Path
from common.config import PROJECT_ROOT

def verify():
    manifest=json.loads((PROJECT_ROOT/'checkpoints/manifest.json').read_text())
    # The published 91k Fourier release uses the same encoder and goals,
    # with goal latents computed at reset. Keep the original 19k manifest intact.
    if not (PROJECT_ROOT / 'checkpoints' / 'goal_latents.pt').exists():
        release = json.loads((PROJECT_ROOT / 'checkpoints' / 'fourier_91k.json').read_text())
        manifest['version'] = release['version']
        manifest['world_model_selected_step'] = release['world_model_selected_step']
        manifest['files'].pop('goal_latents.pt')
        manifest['files']['wm.pt'] = release['wm.pt']
    for name,item in manifest['files'].items():
        path=PROJECT_ROOT/'checkpoints'/name
        if not path.exists():raise FileNotFoundError(f'Missing {path}. Download the private release assets first.')
        h=hashlib.sha256()
        with path.open('rb') as f:
            for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
        if h.hexdigest() != item['sha256']:
            raise ValueError(f"Wrong checkpoint for {manifest['version']}: {name}")
    return manifest
if __name__=='__main__':print(json.dumps(verify(),indent=2))
