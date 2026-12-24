import os, ctypes as ct, numpy as np, threadpoolctl, random, time, csv
from bonsai_cpu import _load
assert len(os.sched_getaffinity(0))==1
print(threadpoolctl.threadpool_info(),flush=True)
d=ct.CDLL('./dense.so')
d.initialize.restype=ct.POINTER(ct.c_float)
d.project.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_void_p];d.project.restype=None
W=np.ctypeslib.as_array(d.initialize(),shape=(34816,5120))
np.random.seed(42);random.seed(42)
with open('dense.csv','w') as f:
 out=csv.writer(f)
 out.writerow(['batch','round','method','ms','rel_l2'])
 for B in (1,32):
  xi=np.empty((B,5120),np.int8)
  x=xi.astype(np.float32)
  funcs={'FP32':lambda y:np.matmul(x,W.T,out=y)}
  for i,name in enumerate(['FP16','BF16','INT8','Q2']):
   funcs[name]=lambda y,i=i:d.project(i,B,x.ctypes.data,xi.ctypes.data,y.ctypes.data)
  funcs['Compact']=lambda y:_load(False)(xi,B,y)
  if B==32:funcs['Fast']=lambda y:_load(True)(xi,B,y)
  ys={k:np.empty((B,len(W)),np.float32) for k in funcs}
  times={k:[] for k in funcs}
  for it in range(-2,21):
   xi[:]=np.random.randint(-128,128,xi.shape,dtype=np.int8);x[:]=xi
   order=list(funcs)
   random.shuffle(order)
   for k in order:
    t=time.perf_counter_ns()
    v=funcs[k](ys[k])
    ms=(time.perf_counter_ns()-t)*1e-6
    if isinstance(v,int):assert v==0
    if it>=0:times[k].append(ms)
   for k,y in ys.items():
    err=np.linalg.norm(y-ys['Q2'])/np.linalg.norm(ys['Q2'])
    if it==-2:print(B,k,err,flush=True)
    if k in ['INT8','Compact','Fast']:assert np.array_equal(y,ys['Q2'])
    assert err<(.01 if k=='BF16' else 1e-5)
    if it>=0:out.writerow([B,it,k,times[k][-1],err])
   f.flush()
  for k,a in times.items():print(B,k,np.percentile(a,[10,50,90]),flush=True)
