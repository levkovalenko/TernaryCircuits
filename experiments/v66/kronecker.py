"""Certified rank lower bounds on the V53 panels via exact reduction modulo 3."""
import csv
from hashlib import sha256
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent


def rank3(batch):
    # Process all panels at once. Each pivot step clears the entire column.
    if batch.shape[1]>batch.shape[2]:
        batch=batch.transpose(0,2,1)
    a=np.ascontiguousarray(batch%3,dtype=np.int16)
    n,m,k=a.shape
    count=np.zeros(n,dtype=int)
    indices=np.arange(n)
    for j in range(k):
        nz=a[:,:,j]!=0
        alive=(np.arange(m)[None,:]>=count[:,None])&nz
        ok=alive.any(axis=1)
        if not ok.any():
            if (count==m).all():
                break
            continue
        ii=indices[ok]
        piv=alive[ok].argmax(axis=1)
        to=count[ok]
        row=a[ii,piv].copy()
        a[ii,piv]=a[ii,to]
        row=(row*row[:,j,None])%3  # 2 is its own inverse
        a[ii,to]=0
        a[ii]=(a[ii]-a[ii,:,j,None]*row[:,None,:])%3
        a[ii,to]=row
        count[ok]+=1
    return count


def main():
    w=np.load(root.parent/'v53/cache/panels.npy')
    with open(root.parent/'v53/out/sample.csv') as f:
        manifest=list(csv.DictReader(f))
    assert w.shape==(321,64,32)
    assert all(sha256(a.tobytes()).hexdigest()==r['sha256'] for a,r in zip(w,manifest))
    assert list(rank3(np.array([[[0,0],[0,0]],[[1,2],[2,1]],[[0,1],[1,1]]])))==[0,1,2]
    print('r1 c1 r2 c2 max_rank min_bound full_rank_panels storage_wins_possible dense_work_wins_possible')
    for r1 in (1,2,4,8,16,32,64):
        for c1 in (1,2,4,8,16,32):
            r2,c2=64//r1,32//c1
            if min(r1*c1,r2*c2)==1:
                continue
            z=w.reshape(-1,r1,r2,c1,c2).transpose(0,1,3,2,4).reshape(-1,r1*c1,r2*c2)
            rank=rank3(z)
            maximum=min(r1*c1,r2*c2)
            storage=rank*(r1*c1+r2*c2)
            work=rank*min(r1*c1*c2+r1*c2*r2,r2*c2*c1+r2*c1*r1)
            print(r1,c1,r2,c2,maximum,rank.min(),sum(rank==maximum),sum(storage<2048),sum(work<2048))


if __name__=='__main__':
    main()
