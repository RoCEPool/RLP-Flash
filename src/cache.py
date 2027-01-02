import os,time,json,ctypes as c,hashlib
from collections import OrderedDict,Counter
from concurrent.futures import ThreadPoolExecutor
from source import ROOT,part,save
from gpu import GPU,P,I,S,R,np
from pathlib import Path
M=1<<20
E=6*M
meta=json.loads(Path('meta.json').read_text())
def floats(buf):
    return (np.frombuffer(buf,np.uint16).astype(np.uint32)<<16).view(np.float32)
def raw(key):
    f,a,n,shape,dt=meta[key]
    if n>100000000:b=b''.join((ROOT/(key+'.'+str(i))).read_bytes() for i in range(0,n,32*M))
    else:b=(ROOT/key).read_bytes()
    assert len(b)==n
    return b
def get(key):return floats(raw(key)).reshape(meta[key][3])
fetched=[0]
def path(k):return ROOT/'experts'/str(k)
def retrieve(k):
    file=path(k)
    if file.exists() and file.stat().st_size==E:return file.read_bytes(),'ssd'
    if os.environ.get('RLP_OFFLINE'):raise RuntimeError('missing expert '+str(k))
    # RLP_MAX_FETCH bounds the downloads of one run.
    fetched[0]+=1
    if fetched[0]>int(os.environ.get('RLP_MAX_FETCH',1<<30)):raise RuntimeError('download limit reached at expert '+str(k))
    pieces=[]
    for name in ['down','gate','up']:
        f,a,n,_,_=meta[f'model.layers.{k//512}.mlp.experts.{k%512}.{name}_proj.weight']
        assert n==2*M
        if pieces and pieces[-1][0]==f and pieces[-1][1]+pieces[-1][2]==a:pieces[-1][2]+=n
        else:pieces.append([f,a,n])
    b=b''.join(part(*p) for p in pieces)
    assert len(b)==E
    # RLP_KEEP_RAW=0 keeps only the packed expert, a quarter of the disk space.
    if os.environ.get('RLP_KEEP_RAW','1')!='0':save(file,b)
    return b,'network'

def execute(self,x,slots):
    """Evaluate ten routed experts for each row of x. Returns one row of 2048 per expert."""
    g=self.g
    x=np.ascontiguousarray(x,np.float32).reshape(-1,2048)
    n=len(x)*10
    assert len(slots)==n and len(x)<=self.batch
    out=np.empty((n,2048),np.float32)
    g.call('cuMemcpyHtoD_v2',P(self.ids),(I*n)(*slots),S(4*n))
    g.call('cuMemcpyHtoD_v2',P(g.x),P(x.ctypes.data),S(x.nbytes))
    for j,(a,b,rows) in enumerate(((g.x,self.tmp,512),(self.tmp,g.y,2048))):
        args=[P(self.base),P(self.ids),P(a),P(b),I(j)]
        g.call('cuLaunchKernel',g.prefill,rows//4,n,1,128,1,1,0,None,(P*5)(*[c.addressof(v) for v in args]),None)
    g.call('cuMemcpyDtoH_v2',P(out.ctypes.data),P(g.y),S(out.nbytes))
    return out
