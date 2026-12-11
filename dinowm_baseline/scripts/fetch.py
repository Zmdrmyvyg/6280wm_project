"""Download one URL to a file, resuming after dropped connections until the size matches.

  python3 fetch.py <url> <destination>
"""
from pathlib import Path
import sys
import time
import urllib.request

AGENT = {'User-Agent': 'curl/8'}


def remote_size(url):
    with urllib.request.urlopen(urllib.request.Request(url, method='HEAD', headers=AGENT), timeout=60) as r:
        return int(r.headers['Content-Length'])


def main():
    url, dest = sys.argv[1], Path(sys.argv[2])
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = None
    for attempt in range(2000):
        try:
            if size is None:
                size = remote_size(url)
            have = dest.stat().st_size if dest.exists() else 0
            if have == size:
                print(f'{dest.name}: complete, {size} bytes', flush=True)
                return 0
            if have > size:
                dest.unlink()
                have = 0
            request = urllib.request.Request(url, headers=dict(AGENT, Range=f'bytes={have}-'))
            with urllib.request.urlopen(request, timeout=90) as r, open(dest, 'ab') as f:
                if r.status != 206:
                    raise OSError(f'server ignored the range request (status {r.status})')
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except Exception as error:
            have = dest.stat().st_size if dest.exists() else 0
            print(f'{dest.name}: retry {attempt+1} at {have} bytes after {type(error).__name__}: {error}', flush=True)
            time.sleep(15)
    return 1


if __name__ == '__main__':
    sys.exit(main())
