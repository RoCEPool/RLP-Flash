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
def get(key):
    f,a,n,shape,dt=meta[key]
    if n>100000000:b=b''.join((ROOT/(key+'.'+str(i))).read_bytes() for i in range(0,n,32*M))
    else:b=(ROOT/key).read_bytes()
    assert len(b)==n
    return floats(b).reshape(shape)
def path(k):return ROOT/'experts'/str(k)
def retrieve(k):
    file=path(k)
    if file.exists() and file.stat().st_size==E:return file.read_bytes(),'ssd'
    if os.environ.get('RLP_OFFLINE'):raise RuntimeError('missing expert '+str(k))
    pieces=[]
    for name in ['down','gate','up']:
        f,a,n,_,_=meta[f'model.layers.{k//512}.mlp.experts.{k%512}.{name}_proj.weight']
        assert n==2*M
        if pieces and pieces[-1][0]==f and pieces[-1][1]+pieces[-1][2]==a:pieces[-1][2]+=n
        else:pieces.append([f,a,n])
    b=b''.join(part(*p) for p in pieces)
    assert len(b)==E
    save(file,b)
    return b,'network'

class ExpertPool:
    def __init__(self,threads,ram_gib=24):
        self.threads=threads
        self.g=g=GPU()
        self.capacity=min(480,(g.free()-300*M)//E)
        if self.capacity<48:raise MemoryError()
        self.base=g.alloc(self.capacity*E)
        self.host=OrderedDict()
        self.limit=int(ram_gib*1024//6)
        self.gcache=OrderedDict()
        self.stats=Counter()
        self.trace=[]
        self.ids=g.alloc(40)
        self.tmp=g.alloc(10*512*4)
        (ROOT/'experts').mkdir(exist_ok=True)
    def close(self):self.g.call('cuCtxDestroy_v2',self.g.ctx)
    def step(self,l,selected,x):
        keys=[l*512+int(i) for i in selected]
        assert len(set(keys))==10
        jobs={}
        slots=[]
        sources=[]
        for k in keys:
            if k in self.gcache:self.gcache.move_to_end(k)
            if k in self.host:self.host.move_to_end(k)
            if k not in self.host and k not in self.gcache:jobs[k]=self.threads.submit(retrieve,k)
        for k in keys:
            if k in self.gcache:src='gpu'
            else:
                if k in jobs:
                    b,src=jobs[k].result()
                    if len(self.host)>=self.limit:self.host.popitem(last=False)
                    self.host[k]=b
                else:src='dram'
                if len(self.gcache)==self.capacity:_,slot=self.gcache.popitem(last=False)
                else:slot=len(self.gcache)
                self.gcache[k]=slot
                self.g.call('cuMemcpyHtoD_v2',P(self.base+slot*E),c.c_char_p(self.host[k]),S(E))
            self.stats[src]+=1
            sources.append(src)
            slots.append(self.gcache[k])
        self.trace.append([keys,sources])
        return self.execute(x,slots)
    def execute(self,x,slots):
        g=self.g
        x=np.ascontiguousarray(x,np.float32)
        out=np.empty((10,2048),np.float32)
        g.call('cuMemcpyHtoD_v2',P(self.ids),(I*10)(*slots),S(40))
        g.call('cuMemcpyHtoD_v2',P(g.x),P(x.ctypes.data),S(x.nbytes))
        for j,(a,b,rows) in enumerate(((g.x,self.tmp,512),(self.tmp,g.y,2048))):
            args=[P(self.base),P(self.ids),P(a),P(b),I(j)]
            g.call('cuLaunchKernel',g.prefill,rows//4,10,1,128,1,1,0,None,(P*5)(*[c.addressof(v) for v in args]),None)
        g.call('cuMemcpyDtoH_v2',P(out.ctypes.data),P(g.y),S(out.nbytes))
        return out
