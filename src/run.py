"""Demand-only Q4. No access to reference routes or tokens at inference time."""
from next import Next,Tokenizer,silu
from cache import *
from packing import pack,unpack,PACKED,QDIR
from store import Store
from dense import Dense,LEVELS
import argparse,heapq
STORE=None
def lookup(k):
    """Bring one expert within reach of the GPU. A packed expert is read into the file cache; a missing one is downloaded raw."""
    if k in STORE:
        STORE.touch(STORE.pos[k])
        return None,'ssd'
    return retrieve(k)

class Pool:
    def __init__(self,threads,cap,bonus,dense='none',bits=4):
        self.threads=threads
        self.dense=None
        self.open(cap,dense,bits)
        # Host tier: the memory-mapped expert pack, kept in RAM by the operating system's file cache.
        # host holds the experts this process has read, so they can go to the GPU without a disk wait.
        self.host=set()
        self.warmers=None
        self.gcache={}
        self.stats=Counter()
        self.freq=Counter()
        self.priority={}
        # Eviction order: lowest priority first, oldest resident first on a tie. Entries go stale when a key is touched or evicted.
        self.heap=[]
        self.since={}
        self.trace=[]
        self.bonus=bonus
        self.validation=[]
        self.samples=[]
        # Prefetch: guesses uploaded before their layer asks. ahead is the number of guesses per layer, 0 turns it off.
        self.ahead=0
        self.fresh=set()
        self.early={}
        self.ahead_log=[]
        self.ahead_count=Counter()
        self.packs=0
        # Seconds by stage: read (waiting for files or downloads), pack, upload, gpu (expert kernels).
        self.seconds=Counter()
    def open(self,cap,dense,bits):
        self.g=g=GPU()
        if LEVELS[dense]:
            t=time.perf_counter()
            self.dense=Dense(g,self.threads,dense,bits)
            print('shared matrices on GPU',len(self.dense.at),'bytes',g.allocated,'seconds',round(time.perf_counter()-t,2),flush=True)
        # cap 0 takes every slot that fits beside the shared matrices.
        self.capacity=min(cap or 1<<30,(g.free()-160*M)//PACKED)
        if self.capacity<32:raise MemoryError()
        self.base=g.alloc(self.capacity*PACKED)
        # Every expert of a batch stays resident until the launch.
        self.batch=min(g.batch,self.capacity//10)
        self.ring=[g.pin(PACKED)[1] for _ in range(32)]
        self.turn=self.queued=0
        self.ids=g.alloc(40*self.batch)
        self.tmp=g.alloc(10*512*4*self.batch)
        print('slots',self.capacity,'batch',self.batch,'CUDA allocation',g.allocated,flush=True)
    def upload(self,slot,b):
        """Queue one expert for the GPU from page-locked memory. The copy finishes before any kernel launched after it."""
        g=self.g
        if self.queued==len(self.ring):
            g.call('cuCtxSynchronize')
            self.queued=0
        h=self.ring[self.turn]
        self.turn=(self.turn+1)%len(self.ring)
        self.queued+=1
        c.memmove(h,self.source(b),PACKED)
        g.call('cuMemcpyHtoDAsync_v2',P(self.base+slot*PACKED),P(h),S(PACKED),None)
    def source(self,b):return b.ctypes.data if isinstance(b,np.ndarray) else b
    def run(self,x,slots):
        out=execute(self,x,slots)
        self.queued=0
        return out
    def prefetch(self,l,guesses):
        """Upload the guessed experts of layer l that are in host memory and not on the GPU. Never downloads for a guess."""
        t=time.perf_counter()
        keys=[l*512+int(i) for i in guesses]
        protect=set(keys)
        put=[]
        for k in keys:
            if k in self.gcache:continue
            if k not in self.host:
                # Not read yet: start the disk read now so a later guess or the request itself finds it in RAM.
                if k in STORE and k not in self.early:
                    for old in [o for o,f in self.early.items() if f.done()]:
                        self.host.add(old)
                        del self.early[old]
                    if len(self.early)>256:self.early.clear()
                    self.early[k]=self.threads.submit(lookup,k)
                continue
            if len(self.gcache)<self.capacity:slot=len(self.gcache)
            else:slot=self.gcache.pop(self.victim(protect))
            self.gcache[k]=slot
            self.since[k]=len(self.trace)*10-1+len(put)/100
            self.upload(slot,STORE.view(k))
            self.priority[k]=(len(self.trace)+self.bonus*min(self.freq[k],3),-10-len(put))
            heapq.heappush(self.heap,(self.priority[k],self.since[k],k))
            self.fresh.add(k)
            put.append(k)
        if put:
            self.ahead_log.append([len(self.trace),put,keys])
            self.ahead_count['uploads']+=len(put)
        self.seconds['prefetch']+=time.perf_counter()-t
    def pack(self,b):return pack(self.g,b)
    def close(self):
        if self.warmers:self.warmers.shutdown(wait=True,cancel_futures=True)
        self.g.call('cuCtxDestroy_v2',self.g.ctx)
    def warm(self,wait=False):
        """Read the whole expert pack into the file cache on background threads, in file order. Returns at once unless wait is set."""
        t=time.perf_counter()
        order=sorted(STORE.pos,key=STORE.pos.get)
        def chunk(keys):
            STORE.touch(STORE.pos[keys[0]],len(keys))
            self.host.update(keys)
        if self.warmers is None:self.warmers=ThreadPoolExecutor(4)
        jobs=[self.warmers.submit(chunk,order[a:a+64]) for a in range(0,len(order),64)]
        if wait:
            for j in jobs:j.result()
        return len(order),time.perf_counter()-t
    def step(self,l,selected,x):
        return self.group(l,[selected],x[None])[0]
    def step_batch(self,l,selected,x):
        """Prefill. All prompt tokens of one layer, in groups that fit one kernel launch."""
        n=self.batch
        return np.concatenate([self.group(l,selected[a:a+n],x[a:a+n]) for a in range(0,len(x),n)])
    def group(self,l,selected,x):
        clock=time.perf_counter
        rows=[[l*512+int(i) for i in r] for r in selected]
        protect={k for r in rows for k in r}
        assert len(protect)<=self.capacity
        jobs={}
        for keys in rows:
            assert len(set(keys))==10
            for k in keys:
                if k not in self.host and k not in self.gcache and k not in jobs:jobs[k]=self.early.pop(k,None) or self.threads.submit(lookup,k)
        slots=[]
        for keys in rows:
            sources=[]
            for rank,k in enumerate(keys):
                if k in self.gcache:
                    src='gpu'
                    slot=self.gcache[k]
                    if k in self.fresh:
                        self.fresh.discard(k)
                        self.ahead_count['hits']+=1
                else:
                    if k in jobs:
                        t=clock()
                        b,src=jobs.pop(k).result()
                        self.seconds['read']+=clock()-t
                        if b is not None:
                            t=clock()
                            STORE.add(k,self.pack(b))
                            self.packs+=1
                            if self.packs%200==0:print('fetched and packed',self.packs,'experts',time.strftime('%H:%M:%S'),flush=True)
                            self.seconds['pack']+=clock()-t
                        self.host.add(k)
                    else:src='dram'
                    if len(self.gcache)<self.capacity:slot=len(self.gcache)
                    else:slot=self.gcache.pop(self.victim(protect))
                    self.gcache[k]=slot
                    self.since[k]=len(self.trace)*10+rank
                    t=clock()
                    self.upload(slot,STORE.view(k))
                    self.seconds['upload']+=clock()-t
                self.freq[k]+=1
                self.priority[k]=(len(self.trace)+self.bonus*min(self.freq[k]-1,3),-rank)
                heapq.heappush(self.heap,(self.priority[k],self.since[k],k))
                slots.append(slot)
                sources.append(src)
                self.stats[src]+=1
            assert len(set(slots[-10:]))==10
            self.trace.append([keys,sources])
        t=clock()
        out=self.run(x,slots).reshape(len(rows),10,2048)
        self.seconds['gpu']+=clock()-t
        if len(self.samples)==l:
            # One routed expert per layer is recomputed in NumPy after generation, off the first-token path.
            self.samples.append((bytes(STORE.view(rows[0][0])),x[0].copy(),out[0,0].copy()))
        return out
    def victim(self,protect):
        held=[]
        while True:
            e=heapq.heappop(self.heap)
            p,since,k=e
            if k not in self.gcache or self.priority[k]!=p or self.since[k]!=since:continue
            if k in protect:held.append(e)
            else:break
        for e in held:heapq.heappush(self.heap,e)
        if k in self.fresh:
            # A guess that left the GPU without ever being asked for.
            self.fresh.discard(k)
            self.ahead_count['wasted']+=1
        return k
    def check(self):
        t=time.perf_counter()
        for b,u,got in self.samples[len(self.validation):]:
            w=unpack(b)
            ref=w[0].reshape(2048,512)@(silu(w[1].reshape(512,2048)@u)*(w[2].reshape(512,2048)@u))
            err=float(np.linalg.norm(got-ref)/max(1e-10,np.linalg.norm(ref)))
            if not err<1e-4:raise ArithmeticError(err)
            self.validation.append(err)
        self.seconds['check']+=time.perf_counter()-t
        return self.validation
def main(argv=None):
    global STORE
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',required=True)
    ap.add_argument('--cap',type=int,default=1920,help='GPU expert slots. 0 uses all free GPU memory')
    ap.add_argument('--dense',choices=list(LEVELS),default='none',help='shared projection matrices evaluated on the GPU')
    ap.add_argument('--dense-bits',type=int,choices=[4,8],default=4)
    ap.add_argument('--prefetch',type=int,default=0,help='experts per layer guessed from the layer input and uploaded before attention runs')
    ap.add_argument('--warm',action='store_true',help='read the expert pack into RAM before the prompt')
    ap.add_argument('--bonus',type=int,default=100)
    ap.add_argument('--online',action='store_true')
    ap.add_argument('--prompt',default='The capital of France is')
    ap.add_argument('--prompt-file',help='UTF-8 text file. Overrides --prompt.')
    ap.add_argument('--tokens',type=int,default=12)
    ap.add_argument('--prefill',choices=['batch','seq'],default='batch',help='seq is the 0.6 token-by-token prefill')
    args=ap.parse_args(argv)
    if not args.online:os.environ['RLP_OFFLINE']='1'
    if Path(args.tag+'.json').exists():raise FileExistsError(args.tag)
    tok=Tokenizer.from_file('tokenizer.json')
    prompt=Path(args.prompt_file).read_text(encoding='utf-8') if args.prompt_file else args.prompt
    STORE=Store(QDIR,PACKED)
    print('expert pack',len(STORE),'adopted',STORE.ingested,flush=True)
    with ThreadPoolExecutor(10) as th:
        p=Pool(th,args.cap,args.bonus,args.dense,args.dense_bits)
        try:
            p.ahead=args.prefetch
            # Waits, so that the timings that follow are not mixed with the background read.
            warm=p.warm(wait=True) if args.warm else (0,0)
            ids=tok.encode(prompt).ids
            data=Next(p,batch=args.prefill=='batch').generate(ids,args.tokens,args.tag,tok)
            data.update(validation=p.check(),check_seconds=p.seconds['check'],pack_count=p.packs,expert_bytes=PACKED,explicit_cuda_bytes=p.g.allocated,bonus=args.bonus,
                dense=args.dense,dense_bits=args.dense_bits,dense_check=p.dense.check() if p.dense else {},
                prefetch_guesses=args.prefetch,prefetch=p.ahead_log,prefetch_count=dict(p.ahead_count),warm_experts=warm[0],warm_seconds=warm[1],
                prefill=args.prefill,prefill_group=p.batch if args.prefill=='batch' else 1)
            Path(args.tag+'.json').write_text(json.dumps(data,indent=2))
        finally:
            p.close()
            STORE.close()
if __name__=='__main__':main()
