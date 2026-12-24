"""Enumerate unordered partitions and direct independent fixed-length fields."""
import csv
import sys
def parts(n,k):
    if n==0:
        yield ()
    for i in range(1,min(n,k)+1):
        for rest in parts(n-i,i):
            yield (i,*rest)
def search():
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow(["split","independent_bits","direct13","entries","zmm_int16"])
    for p in parts(8,8):
        bits=sum((3**k-1).bit_length() for k in p)
        w.writerow(["+".join(map(str,p)),bits,int(bits<=13),sum(3**k for k in p),
                    sum((3**k+31)//32 for k in p)])
if __name__=="__main__":
    search()
