"""Frozen before evaluation. Each short measurement is a prefix of a 24-step run."""
from pathlib import Path
import sys

def order():
    return [s.split() for s in Path("schedule.txt").read_text().splitlines()]


def keys(label):
    src=["riverbank","sensors"]
    if label=="stockend":
        return src+src[::-1]
    if label=="stock":
        return src+src[::-1]+["legacy"]
    if label.startswith("ref"):
        return src+["legacy"] if label=="ref0" else src[::-1]
    r=int(label[-1])
    return (src if r%2==0 else src[::-1])+(["legacy"] if r==0 else [])


if __name__=="__main__":
    for i,k in enumerate(keys(sys.argv[1])):
        print(i, "cal" if k=="legacy" else "test", k, 1000 if k=="legacy" else 16, 1, "warm", 16 if k=="legacy" else 24)
