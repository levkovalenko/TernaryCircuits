"""Store bit-exact checks and differences without publishing model outputs."""
from pathlib import Path
import csv
import hashlib
import numpy as np
from measure import HERE,MODES
from report import selected


def compare(modes):
    rows=[]
    for i in range(7):
        def read(m):
            data=(HERE/f"cache/{m}-{i}.bin").read_bytes()
            logits=np.frombuffer(data,"<f4").astype("f8")
            assert logits.shape==(248320,) and np.isfinite(logits).all()
            return logits,hashlib.sha256(data).hexdigest()
        ref,digest=read("vnni")
        for mode in modes:
            x,h=read(mode)
            cos=x@ref/(np.linalg.norm(x)*np.linalg.norm(ref))
            rows.append([mode,i,np.argmax(x),h,int(h==digest),np.max(abs(x-ref)),cos])
    return rows


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    with (HERE/"out/logits.csv").open("w") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow("mode pos top sha256 identical max_abs cosine".split())
        writer.writerows(compare([*MODES,*("repeat-"+m for m in selected()),"circuit"]))
