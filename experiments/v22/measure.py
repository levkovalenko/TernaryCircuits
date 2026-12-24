"""One process per mode, the same six fixed input IDs as v17."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import re
import subprocess
import time

HERE=Path(__file__).resolve().parent
MODES=("vnni","v20","v21c","stock","v21","v20c","v19")
IDS=[11751,13,248046,198,248045,248068]


def trial(model,mode,cpu,label=None):
    label=label or mode
    prefix=Path("cache")/label
    prefix.with_suffix(".ids").write_text(" ".join(map(str,IDS))+"\n")
    path=Path(f"out/{label}.csv")
    log=prefix.with_suffix(".log")
    print(time.strftime("%T"),"starting",mode,flush=True)
    env=dict(os.environ,TC17=mode)
    with path.open("w") as out,log.open("w") as err:
        proc=subprocess.Popen(["taskset","-c",str(cpu),"./cache/bench",str(model),str(prefix),"1","6","1"],
                              stdout=out,stderr=err,env=env)
        _,status,usage=os.wait4(proc.pid,0)
        proc.returncode=os.waitstatus_to_exitcode(status)
    if proc.returncode:
        raise RuntimeError(f"{mode} exited {proc.returncode}\n"+log.read_text()[-2500:])
    text=log.read_text()
    load=re.findall(r"TCLOAD "+mode+r" ([0-9.]+)",text)
    assert len(load)==1
    markers=re.findall(r"TC22 calls=401 built=(\d+) reused=(\d+)",text)
    if mode.startswith("v2"):
        assert markers==[("257","144")]*9
    elif mode=="v19":
        assert markers==[("401","0")]*9
    else:
        assert not markers
    with path.open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==9 and [int(r["input"]) for r in rows[3:]]==IDS
    with Path(f"out/{label}.txt").open("w") as f:
        print("mode",mode,"load_seconds",load[0],"peak_rss_KiB",usage.ru_maxrss,
              "checked_passes",len(markers),file=f)
    print(time.strftime("%T"),mode,"tok/s",6/sum(float(r["seconds"]) for r in rows[3:]),
          "rss KiB",usage.ru_maxrss,flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("model",type=Path)
    cli.add_argument("--cpu",type=int,default=2)
    cli.add_argument("--modes",nargs="+",choices=MODES,default=MODES)
    args=cli.parse_args()
    model=args.model.resolve()
    os.chdir(HERE)
    with model.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()=="929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe"
    for mode in args.modes:
        trial(model,mode,args.cpu)
