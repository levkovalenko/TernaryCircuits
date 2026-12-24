"""Collect timing-independent checks on the full output of every measured pass."""
import csv
import hashlib
from pathlib import Path
import re
from report import HERE,OUT,plan,read


def collect(profiles=None,here=HERE,out=OUT):
    records=[]
    reference={}
    if profiles is None:
        profiles=plan()
    for mode,series,reps in profiles:
        label=f"{mode}-{series}"
        log=(here/"cache"/f"{label}.log").read_text()
        load=re.findall(r"LOAD,([0-9.]+)",log)
        probes=re.findall(r"READ,(-?\d+),(\d+),([0-9.]+),(\d+)",log)
        assert len(load)==1 and len(probes)==reps+1
        marks=re.findall(r"TC22 calls=401 built=(\d+) reused=(\d+)",log)
        if mode.startswith("v2"):
            assert marks==[("257","144")]*(2+7*reps)
        elif mode=="v19":
            assert marks==[("401","0")]*(2+7*reps)
        elif mode=="circuit":
            assert log.count("TCROW,")==401
        for run in range(reps):
            idx,size,duration,checksum=probes[run+1]
            assert int(idx)==run and int(size)==384*2**20 and int(checksum)==48*2**20
            digest=hashlib.sha256()
            for pos in range(7):
                path=here/"cache"/f"{label}-{run}-{pos}.bin"
                data=path.read_bytes()
                assert len(data)==248320*4
                family="stock" if mode=="stock" else "vnni"
                if (family,pos) not in reference:
                    reference[family,pos]=data
                if data!=reference[family,pos]:
                    raise RuntimeError(f"Different logits: {path.name}")
                digest.update(data)
            records.append([mode,series,run,load[0],size,duration,digest.hexdigest()])
    with (out/"checks.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("mode series run load_s read_bytes read_cpu_s logits_sha256".split())
        writer.writerows(records)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    collect()
