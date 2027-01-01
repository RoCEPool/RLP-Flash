"""Offline A/B inference. Same BF16 tensors and identical native top-10 routing."""
import os
os.environ['RLP_OFFLINE']='1'
from next import *
class Retained(ExpertPool):
    """Keep high-frequency weights, scratch slots allow cold requests without evicting hot weights."""
    def __init__(self,threads,ram_gib):
        super().__init__(threads,ram_gib)
        self.freq=Counter()
        self.round=0
        self.clock={}
        self.validated=0
        self.errors=[]
    def step(self,l,selected,x):
        keys=[l*512+int(i) for i in selected]
        protected=set(keys)
        assert len(protected)==10
        jobs={}
        self.round+=1
        if self.round%480==0:
            for k in self.freq:self.freq[k]*=.80
        for k in keys:
            if k in self.host:self.host.move_to_end(k)
            if k not in self.host and k not in self.gcache:jobs[k]=self.threads.submit(retrieve,k)
            self.clock[k]=self.round
            self.freq[k]+=1
        slots=[]
        sources=[]
        def priority(k):return self.freq[k],self.clock[k]
        for i,k in enumerate(keys):
            if k in self.gcache:slot,src=self.gcache[k],'gpu'
            else:
                if k in jobs:
                    b,src=jobs[k].result()
                    if len(self.host)>=self.limit:self.host.popitem(last=False)
                    self.host[k]=b
                else:src='dram'
                if len(self.gcache)<self.capacity-10:
                    slot=len(self.gcache)
                    self.gcache[k]=slot
                else:
                    victim=min((v for v in self.gcache if v not in protected),key=priority)
                    if priority(k)>priority(victim):
                        slot=self.gcache.pop(victim)
                        self.gcache[k]=slot
                    else:slot=self.capacity-10+i
                self.g.call('cuMemcpyHtoD_v2',P(self.base+slot*E),c.c_char_p(self.host[k]),S(E))
            self.stats[src]+=1
            sources.append(src)
            slots.append(slot)
        assert len(set(slots))==10
        self.trace.append([keys,sources])
        out=self.execute(x,slots)
        if self.validated==l:
            # Independent NumPy recomputation for one real expert at each layer.
            arr=floats(self.host[keys[0]]).reshape(3,-1)
            ref=arr[0].reshape(2048,512)@(silu(arr[1].reshape(512,2048)@x)*(arr[2].reshape(512,2048)@x))
            err=float(np.linalg.norm(ref-out[0])/max(np.linalg.norm(ref),1e-12))
            if err>1e-4:raise ValueError((l,err))
            self.errors.append(err)
            self.validated+=1
        return out
def verify(report,tag,cold):
    assert report['tokens']==cold['tokens']
    a=json.loads(Path(tag+'-trace.json').read_text())
    b=json.loads(Path('cold-trace.json').read_text())
    assert [v[0] for v in a]==[v[0] for v in b]
    assert not any('network' in s for k,s in a)
if __name__=='__main__':
    cold=json.loads(Path('cold.json').read_text())
    t=Tokenizer.from_file('tokenizer.json')
    with ThreadPoolExecutor(6) as threads:
        p=Retained(threads,30)
        try:
            for tag in ['local','warm']:
                p.trace=[]
                p.stats.clear()
                report=Next(p).generate(cold['prompt'],len(cold['tokens']),tag,t)
                verify(report,tag,cold)
            Path('checks.json').write_text(json.dumps(dict(cpu_relative_errors=p.errors,exact_token_and_route_match=True,host_experts=len(p.host),allocated_gpu=p.g.allocated)))
        finally:p.close()
