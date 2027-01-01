"""Demand-only Q4. No access to reference routes or tokens at inference time."""
from next import Next,Tokenizer,silu
from cache import *
from packing import pack,unpack,PACKED,QDIR
import argparse
def lookup(k):
    f=QDIR/str(k)
    if f.exists() and f.stat().st_size==PACKED:return f.read_bytes(),'ssd'
    return retrieve(k)

class Pool:
    def __init__(self,threads,cap,bonus):
        self.threads=threads
        self.g=g=GPU()
        self.capacity=min(cap,(g.free()-160*M)//PACKED)
        if self.capacity<32:raise MemoryError()
        self.base=g.alloc(self.capacity*PACKED)
        self.ids=g.alloc(40)
        self.tmp=g.alloc(10*512*4)
        self.limit=4096
        self.host=OrderedDict()
        self.gcache={}
        self.stats=Counter()
        self.freq=Counter()
        self.priority={}
        self.trace=[]
        self.bonus=bonus
        self.validation=[]
        self.packs=0
        print('slots',self.capacity,'CUDA allocation',g.allocated,flush=True)
    def step(self,l,selected,x):
        keys=[l*512+int(i) for i in selected]
        protect=set(keys)
        assert len(protect)==10
        jobs={}
        slots=[]
        sources=[]
        for k in keys:
            if k in self.host:self.host.move_to_end(k)
            if k not in self.host and k not in self.gcache:jobs[k]=self.threads.submit(lookup,k)
        for rank,k in enumerate(keys):
            if k in self.gcache:
                src='gpu'
                slot=self.gcache[k]
            else:
                if k in jobs:
                    b,src=jobs[k].result()
                    if len(b)==E:
                        b=pack(self.g,b)
                        save(QDIR/str(k),b)
                        self.packs+=1
                    assert len(b)==PACKED
                    if len(self.host)>=self.limit:self.host.popitem(last=False)
                    self.host[k]=b
                else:src='dram'
                if len(self.gcache)<self.capacity:slot=len(self.gcache)
                else:
                    victim=min((v for v in self.gcache if v not in protect),key=self.priority.__getitem__)
                    slot=self.gcache.pop(victim)
                self.gcache[k]=slot
                self.g.call('cuMemcpyHtoD_v2',P(self.base+slot*PACKED),c.c_char_p(self.host[k]),S(PACKED))
            self.freq[k]+=1
            self.priority[k]=(len(self.trace)+self.bonus*min(self.freq[k]-1,3),-rank)
            slots.append(slot)
            sources.append(src)
            self.stats[src]+=1
        assert len(set(slots))==10
        self.trace.append([keys,sources])
        out=execute(self,x,slots)
        if len(self.validation)==l:
            w=unpack(self.host[keys[0]])
            ref=w[0].reshape(2048,512)@(silu(w[1].reshape(512,2048)@x)*(w[2].reshape(512,2048)@x))
            err=float(np.linalg.norm(out[0]-ref)/max(1e-10,np.linalg.norm(ref)))
            if not err<1e-4:raise ArithmeticError(err)
            self.validation.append(err)
        return out
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',required=True)
    ap.add_argument('--cap',type=int,default=1920)
    ap.add_argument('--bonus',type=int,default=100)
    ap.add_argument('--online',action='store_true')
    ap.add_argument('--prompt',default='The capital of France is')
    ap.add_argument('--tokens',type=int,default=12)
    args=ap.parse_args()
    if not args.online:os.environ['RLP_OFFLINE']='1'
    if Path(args.tag+'.json').exists():raise FileExistsError(args.tag)
    tok=Tokenizer.from_file('tokenizer.json')
    with ThreadPoolExecutor(10) as th:
        p=Pool(th,args.cap,args.bonus)
        try:
            ids=tok.encode(args.prompt).ids
            data=Next(p).generate(ids,args.tokens,args.tag,tok)
            data.update(validation=p.validation,pack_count=p.packs,expert_bytes=PACKED,explicit_cuda_bytes=p.g.allocated,bonus=args.bonus)
            Path(args.tag+'.json').write_text(json.dumps(data,indent=2))
        finally:p.g.call('cuCtxDestroy_v2',p.g.ctx)
