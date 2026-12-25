from experiment import root,ct,np,read,write,trace
def collect():
    fn=ct.CDLL(str(root/'cache/matches.so')).matches
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
    fn.restype=None
    records=[]
    ids=[r['input'] for r in read(root.parent/'v48/out/runs.csv') if r['run']=='12']
    assert len(ids)==64
    for name,q,_ in trace():
        data=np.ascontiguousarray(q)
        n=q.shape[1]//4
        assert data.nbytes==n*64*136
        first=name in ('blk.0.attn_gate.weight','blk.0.attn_qkv.weight')
        if first:
            vectors=[r.tobytes() for r in data]
            assert all((u==v)==(a==b) for u,a in zip(ids,vectors) for v,b in zip(ids,vectors))
        for history in (1,16,63):
            totals=np.zeros(4,dtype=np.uint64)
            fn(data.ctypes.data,n,history,totals.ctypes.data)
            if first:
                assert totals[0]==sum(ids[t] in ids[max(0,t-history):t] for t in range(1,64))
            records.append(dict(name=name,history=history,vectors=totals[0],blocks=totals[1],
                                rays=totals[2],covered=totals[3]))
    write(root/'out/matches.csv',records)
if __name__=='__main__': collect()
