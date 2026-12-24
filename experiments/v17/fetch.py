"""Fetch the complete pinned PTQ1_0 model, validating its published LFS digest."""
import argparse
import hashlib
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"v6"))
from source import URL

SIZE = 5993834848
SHA = "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"
CHUNK = 24 << 20


def validate(path):
    with path.open("rb") as f:
        if path.stat().st_size != SIZE or hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError(f"{path}: expected SHA-256 {SHA}")


def download(path, jobs):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        validate(path)
        return
    temp = path.with_suffix(path.suffix+".part")
    with temp.open("xb") as f:
        def piece(start):
            stop = min(start+CHUNK, SIZE)
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{stop-1}"})
            for trial in range(6):
                try:
                    with urllib.request.urlopen(req,timeout=120) as r:
                        if r.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{SIZE}":
                            raise OSError("unexpected byte range")
                        data = r.read(stop-start)
                        if len(data) != stop-start:
                            raise OSError("short range")
                    break
                except OSError:
                    if trial == 5:
                        raise
                    time.sleep(2**trial)
            if os.pwrite(f.fileno(),data,start) != len(data):
                raise OSError("short write")
        try:
            with ThreadPoolExecutor(jobs) as pool:
                for i, _ in enumerate(pool.map(piece,range(0,SIZE,CHUNK)),1):
                    print(f"{min(SIZE,i*CHUNK)}/{SIZE}",flush=True)
            validate(temp)
            os.link(temp,path)
        finally:
            temp.unlink(missing_ok=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path",type=Path)
    cli.add_argument("--jobs",type=int,default=6)
    args = cli.parse_args()
    download(args.path,args.jobs)
