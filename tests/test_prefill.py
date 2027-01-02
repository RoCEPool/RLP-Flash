"""Batch prefill against the 0.6 token-by-token prefill, without a GPU, weights or network.

Synthetic weights at the real tensor shapes. The CUDA calls are replaced by NumPy that follows q4.cu.
Run from the repository root: python tests/test_prefill.py
"""
import functools,json,os,sys,tempfile,time,zlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
work=Path(tempfile.mkdtemp(prefix='rlp-test-'))
os.environ['RLP_CACHE']=str(work/'cache')
import atexit,shutil
atexit.register(shutil.rmtree,work,ignore_errors=True)
os.environ['RLP_OFFLINE']='1'
os.chdir(work)
Path('meta.json').write_text('{}')
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import next as model
import run
from packing import PACKED,QDIR,unpack
from store import Store
from audit import audit
from concurrent.futures import ThreadPoolExecutor

VOCAB=512
SHAPES={'linear_attn.in_proj_qkvz.weight':(12288,2048),'linear_attn.in_proj_ba.weight':(64,2048),
    'linear_attn.conv1d.weight':(8192,1,4),'linear_attn.A_log':(32,),'linear_attn.dt_bias':(32,),
    'linear_attn.norm.weight':(128,),'linear_attn.out_proj.weight':(2048,4096),
    'self_attn.q_proj.weight':(8192,2048),'self_attn.k_proj.weight':(512,2048),'self_attn.v_proj.weight':(512,2048),
    'self_attn.o_proj.weight':(2048,4096),'self_attn.q_norm.weight':(256,),'self_attn.k_norm.weight':(256,),
    'input_layernorm.weight':(2048,),'post_attention_layernorm.weight':(2048,),
    'mlp.gate.weight':(512,2048),'mlp.shared_expert.gate_proj.weight':(512,2048),'mlp.shared_expert.up_proj.weight':(512,2048),
    'mlp.shared_expert.down_proj.weight':(2048,512),'mlp.shared_expert_gate.weight':(1,2048)}
bank={}
def get(key):
    """Four distinct layers reused down the stack keep the test inside a few hundred MB."""
    if key.startswith('model.layers.'):
        _,_,l,name=key.split('.',3)
        slot=(int(l)%4,name)
    else:slot=(0,key)
    if slot not in bank:
        rng=np.random.default_rng(zlib.crc32(repr(slot).encode()))
        name=slot[1]
        if name in ('model.embed_tokens.weight','lm_head.weight'):v=rng.standard_normal((VOCAB,2048))
        elif name=='model.norm.weight' or name.endswith('norm.weight'):v=rng.standard_normal(SHAPES.get(name,(2048,)))*.1
        else:
            shape=SHAPES[name]
            v=rng.standard_normal(shape)*(1/np.sqrt(shape[-1]) if len(shape)==2 else .3)
        bank[slot]=v.astype(np.float32)
    return bank[slot]
model.get=get

def expert(k):
    rng=np.random.default_rng(k)
    scale=(rng.random(49152)*.01+.002).astype(np.float16).tobytes()
    return scale+rng.integers(0,256,PACKED-98304,dtype=np.uint8).tobytes()

weights=functools.lru_cache(48)(unpack)
class Emulated(run.Pool):
    """GPU slots held in a dict. Same bookkeeping as the CUDA pool."""
    def __init__(self,*a):
        super().__init__(*a)
        self.limit=300
    def open(self,cap,dense='none',bits=4):
        self.capacity=cap=min(cap,400)
        self.batch=min(64,cap//10)
        self.vram={}
        self.launches=0
        class G:name='emulated';allocated=0
        self.g=G()
    def upload(self,slot,b):self.vram[slot]=bytes(b)
    def victim(self,protect):
        want=min((v for v in self.gcache if v not in protect),key=lambda v:(self.priority[v],self.since[v]))
        got=super().victim(protect)
        assert got==want,'heap eviction differs from a full scan'
        self.evictions=getattr(self,'evictions',0)+1
        return got
    def close(self):pass
    def run(self,x,slots):
        x=x.reshape(-1,2048)
        assert len(slots)==len(x)*10 and len(x)<=self.batch
        self.launches+=1
        out=np.empty((len(slots),2048),np.float32)
        for t,slot in enumerate(slots):
            w=weights(self.vram[slot])
            u=x[t//10]
            out[t]=w[0].reshape(2048,512)@(model.silu(w[1].reshape(512,2048)@u)*(w[2].reshape(512,2048)@u))
        return out

class Guessing(Emulated):
    """Synthetic weights reuse no experts, so half of each guess list is taken from a reference trace and put in host memory first."""
    reference=None
    def prefetch(self,l,guesses):
        true=[k%512 for k in self.reference[len(self.trace)][0][:6]]
        mixed=true+[int(g) for g in guesses if int(g) not in true][:6]
        for i in mixed[:9]:
            k=l*512+i
            if k not in self.host:
                run.lookup(k)
                self.host.add(k)
        return super().prefetch(l,mixed)
def generate(tag,prompt,tokens,batch,cap,ahead=0,host=None):
    run.STORE=Store(QDIR,PACKED,reserve=0)
    class Tok:
        def decode(self,ids):return ' '.join(map(str,ids))
    with ThreadPoolExecutor(10) as th:
        p=(Guessing if ahead else Emulated)(th,cap,100)
        p.ahead=ahead
        p.reference=host
        t=time.perf_counter()
        data=model.Next(p,batch=batch).generate(prompt,tokens,tag,Tok())
        data.update(validation=p.check(),pack_count=p.packs,expert_bytes=PACKED,explicit_cuda_bytes=0,bonus=100,
            prefill='batch' if batch else 'seq',prefill_group=p.batch if batch else 1,prefetch=p.ahead_log)
        Path(tag+'.json').write_text(json.dumps(data))
    run.STORE.close()
    return data,json.loads(Path(tag+'-trace.json').read_text()),p

def load_json(tag):return json.loads(Path(tag+'.json').read_text())
def residency(tag):
    """The auditor replays eviction from the trace and raises if a recorded GPU hit was not resident."""
    import audit as a
    real=a.load
    a.load=lambda s:real(str(s).replace(str(Path(s).parent/'cold'),tag) if Path(s).name.startswith('cold') else s)
    try:return a.audit(tag)
    finally:a.load=real

if __name__=='__main__':
    # Every expert the model asks for exists: write it to the legacy one-file layout or serve it as a packed read.
    def lookup(k):
        if k not in run.STORE:run.STORE.add(k,expert(k))
        run.STORE.touch(run.STORE.pos[k])
        return None,'ssd'
    run.lookup=lookup

    # 1. Legacy files written by 0.6 are adopted into the pack on start.
    QDIR.mkdir(parents=True)
    for k in (7,600,24575):(QDIR/str(k)).write_bytes(expert(k))
    s=Store(QDIR,PACKED,reserve=0)
    assert s.ingested==3 and s.read(600)==expert(600) and s.read(5) is None and bytes(s.view(600))==expert(600)
    s.add(9,expert(9))
    assert bytes(s.view(9))==expert(9) and bytes(s.view(7))==expert(7)
    s.touch(0,4)
    s.close()
    with open(QDIR/'experts.pack','ab') as f:f.write(b'x'*100)          # torn tail from a crash
    s=Store(QDIR,PACKED,reserve=0)
    assert len(s)==4 and s.ingested==0 and s.read(24575)==expert(24575)
    s.close()
    print('store: adopt, reopen and torn-tail recovery ok')

    rng=np.random.default_rng(1)
    for cap,n in ((400,6),(40,6)):
        prompt=rng.integers(0,VOCAB,n).tolist()
        a,ta,pa=generate(f'seq{cap}',prompt,2,False,cap)
        b,tb,pb=generate(f'batch{cap}',prompt,2,True,cap)
        assert a['tokens']==b['tokens'],(a['tokens'],b['tokens'])
        assert [k for k,_ in ta]==[k for k,_ in tb],'routes differ'
        assert len(tb)==48*(n+1)
        for tag in (f'seq{cap}',f'batch{cap}'):
            row=residency(tag)
            assert row['same_tokens'] and row['same_position_overlap']==1
        if cap>=10*n:assert ta==tb,'sources differ although nothing had to be protected'
        assert pa.evictions>0 and pb.evictions>0
        assert pb.launches==48*(-(-n//pb.batch))+48,pb.launches
        top=max(abs(x-y) for r,s in zip(a['rows'],b['rows']) for x,y in zip(r['top5'],s['top5']))
        assert top==0
        assert set(b['rows'][0]['stages'])=={'read','pack','upload','gpu','prefetch','head','cpu'}
        print(f'slots {cap}: tokens, routes and top-5 identical; audit passed; prefill launches {48*(-(-n//pb.batch))} vs {48*n}')

    # Prefetch: guesses uploaded before the request change neither tokens nor routes, and the auditor can replay them.
    for cap in (400,40):
        prompt=rng.integers(0,VOCAB,4).tolist()
        a,ta,pa=generate(f'plain{cap}',prompt,4,True,cap)
        b,tb,pb=generate(f'ahead{cap}',prompt,4,True,cap,ahead=12,host=ta)
        assert a['tokens']==b['tokens'] and [k for k,_ in ta]==[k for k,_ in tb]
        rows=[residency(f'plain{cap}'),residency(f'ahead{cap}')]
        assert rows[0]['prefetch_uploads']==0 and rows[1]['prefetch_uploads']==pb.ahead_count['uploads']>0
        assert rows[1]['prefetch_hits']>0 and rows[1]['vram_pct']>rows[0]['vram_pct']
        assert abs(rows[1]['demand_gpu_pct']+100*rows[1]['prefetch_hits']/rows[1]['requests']-rows[1]['vram_pct'])<1e-9
        assert rows[1]['uploaded_MB_per_step']>1.671168*(rows[1]['requests']-rows[1]['gpu_hits'])/3
        print(f"slots {cap}: prefetch keeps tokens and routes; resident at request {rows[0]['vram_pct']:.1f}% -> {rows[1]['vram_pct']:.1f}%, "
              f"{pb.ahead_count['hits']} used of {pb.ahead_count['uploads']} guesses uploaded, audit passed")

    # 2. Layer outputs agree to float precision on a longer prompt, including the causal attention layers.
    x=get('model.embed_tokens.weight')[rng.integers(0,VOCAB,24)]
    run.STORE=Store(QDIR,PACKED,reserve=0)
    with ThreadPoolExecutor(10) as th:
        one,two=model.Next(Emulated(th,240,100),False),model.Next(Emulated(th,240,100),True)
        y=z=x
        worst=0
        for l in range(8):
            t=time.perf_counter()
            y=np.stack([one.layer(l,v) for v in y])
            mid=time.perf_counter()
            z=two.layer_batch(l,z)
            end=time.perf_counter()
            worst=max(worst,float(np.abs(y-z).max()/np.abs(y).max()))
        assert worst<1e-4,worst
        assert [k for k,_ in one.pool.trace]==[k for k,_ in two.pool.trace]
    print(f'24-token prompt, 8 layers: max relative difference {worst:.1e}, same routes')
    run.STORE.close()

    # Shared matrices on the GPU: packing numerics and the decoder wiring, with INT8 emulated in NumPy.
    from dense import pack_np,unpack_np,size,LEVELS
    v=rng.standard_normal(64*4096).astype(np.float32)
    for bits,limit in ((8,.01),(4,.15)):
        b=pack_np(v,bits)
        assert len(b)==size(len(v),bits)
        err=np.linalg.norm(unpack_np(b,len(v),bits)-v)/np.linalg.norm(v)
        assert err<limit,(bits,err)
        print(f'INT{bits} packing relative error {err:.4f}')
    class EmuDense:
        seconds=0
        def __init__(self):
            self.at={f'model.layers.{l}.{n}':(None,*get(f'model.layers.{l}.{n}').shape) for l in range(4) for n in LEVELS['all'] if (l+1)%4==0 or 'linear' in n}
            self.at={k:v for k,v in self.at.items() if ('self_attn' in k)==((int(k.split('.')[2])+1)%4==0)}
            self.w={}
        def mm(self,key,x):
            _,rows,cols=self.at[key]
            if key not in self.w:self.w[key]=unpack_np(pack_np(get(key),8),rows*cols,8).reshape(rows,cols)
            return np.ascontiguousarray(x,np.float32).reshape(-1,cols)@self.w[key].T
    run.STORE=Store(QDIR,PACKED,reserve=0)
    with ThreadPoolExecutor(10) as th:
        x=get('model.embed_tokens.weight')[rng.integers(0,VOCAB,6)]
        nets=[]
        shared=EmuDense()
        for dense,batch in ((False,False),(True,False),(True,True)):
            p=Emulated(th,240,100)
            if dense:p.dense=shared
            nets.append(model.Next(p,batch))
        ys=[x,x,x]
        for l in range(4):
            ys=[n.layer_batch(l,y) if n.batch else np.stack([n.layer(l,t) for t in y]) for n,y in zip(nets,ys)]
        a,b,c2=ys
        assert np.abs(b-c2).max()/np.abs(b).max()<1e-4
        gap=float(np.linalg.norm(a-b)/np.linalg.norm(a))
        assert gap<.1,gap
        assert len(nets[1].dense.w)==len(nets[1].dense.at)==8
        del nets,shared,ys,a,b,c2,p
        import gc
        gc.collect()
    run.STORE.close()
    print(f'shared matrices through the packed path: batch and single-token agree; INT8 against FP32 after 4 layers {gap:.4f}')

    # The recurrence kernels in q4.cu, written out in NumPy index for index, against Next.recur over several tokens.
    sig=model.sig
    def conv_kernel(qkvz,c,w):
        ch=np.arange(8192)
        x=np.where(ch<2048,qkvz[np.clip(ch//128,0,15)*768+ch%128],np.where(ch<4096,qkvz[np.clip((ch-2048)//128,0,15)*768+128+(ch-2048)%128],
            qkvz[np.clip((ch-4096)//256,0,15)*768+256+(ch-4096)%256]))
        a1,b1,d1=c[:,1].copy(),c[:,2].copy(),c[:,3].copy()
        c[:,0],c[:,1],c[:,2],c[:,3]=a1,b1,d1,x
        t=a1*w[:,0]+b1*w[:,1]+d1*w[:,2]+x*w[:,3]
        return t*sig(t)
    def state_kernel(co,ba,qkvz,S,A,dt,nw):
        y=np.empty((32,128),np.float32)
        for h in range(32):
            g=h//2
            qc,kc=co[g*128:g*128+128],co[2048+g*128:2048+g*128+128]
            nq,nk=1/np.sqrt(1e-6+(qc*qc).sum()),1/np.sqrt(1e-6+(kc*kc).sum())
            decay=np.exp(-np.exp(A[h])*np.log1p(np.exp(ba[g*4+2+h%2]+dt[h])))
            delta=(co[4096+h*128:4096+h*128+128]-decay*nk*(kc@S[h]))*sig(ba[g*4+h%2])
            S[h]=decay*S[h]+np.outer(kc*nk,delta)
            acc=(qc@S[h])*nq*0.08838834764831845
            z=qkvz[g*768+512+(h%2)*128:g*768+512+(h%2)*128+128]
            y[h]=acc/np.sqrt((acc*acc).sum()/128+1e-6)*nw*z*sig(z)
        return y.ravel()
    net=model.Next(type('P',(),{})(),False)
    wl=lambda k:get('model.layers.0.linear_attn.'+k)
    c0,S0=np.zeros((8192,4),np.float32),np.zeros((32,128,128),np.float32)
    worst=0
    for step in range(6):
        qkvz,ba=rng.standard_normal(12288).astype(np.float32),rng.standard_normal(64).astype(np.float32)
        want=net.recur(0,qkvz,ba,wl)
        got=state_kernel(conv_kernel(qkvz,c0,wl('conv1d.weight')[:,0]),ba,qkvz,S0,wl('A_log'),wl('dt_bias'),wl('norm.weight'))
        worst=max(worst,float(np.abs(got-want).max()/np.abs(want).max()))
    assert worst<1e-4 and np.abs(S0-net.state[0]).max()/np.abs(S0).max()<1e-4 and np.abs(c0-net.conv[0]).max()<1e-6,worst
    print(f'recurrence kernel layout: six tokens match Next.recur to {worst:.1e}')
    del net,c0,S0
    weights.cache_clear()
    gc.collect()

    # Prefill while typing: chunked feeding with a correction in the middle must end in the same state as one pass at Enter.
    from session import Session
    class Chars:
        def encode(self,t):return type('R',(),dict(ids=[ord(ch)%VOCAB for ch in t]))
    run.STORE=Store(QDIR,PACKED,reserve=0)
    with ThreadPoolExecutor(10) as th:
        final='ab cd ef'
        one=Session(Emulated(th,240,100),Chars())
        ref=one.finish(final)
        n,_=one.pool.warm(wait=True)
        assert n==len(run.STORE) and one.pool.host>=set(run.STORE.pos)
        one.pool.warmers.shutdown()
        s=Session(Emulated(th,240,100),Chars())
        fed=[]
        for typed in ('a','ab ','ab c','ab cx ','ab cx e','ab cd ','ab cd e','ab cd ef'):
            fed.append(s.advance(typed,budget=3))
        assert s.rollbacks==1 and s.wasted>0 and sum(fed)>0,(s.rollbacks,s.wasted,fed)
        ahead=len(s.fed)
        got=s.finish(final)
        assert 0<ahead<len(final) and s.fed==one.fed
        gap=float(np.abs(got-ref).max()/np.abs(ref).max())
        assert gap<1e-4 and got.argmax()==ref.argmax(),gap
        assert list(s.generate(got,2))==list(one.generate(ref,2))
        del one,s
        gc.collect()
    run.STORE.close()
    print(f'typing with a correction: {ahead} of {len(final)} tokens ran before Enter, logits match one pass to {gap:.1e}')

    # 3. The command-line path and the benchmark's own bookkeeping, with the run executed in-process.
    import bench
    run.Store=lambda folder,size:Store(folder,size,reserve=0)
    class Tok:
        from_file=staticmethod(lambda _:Tok())
        def encode(self,s):return type('R',(),dict(ids=[ord(ch)%VOCAB for ch in s]))
        def decode(self,ids):return ' '.join(map(str,ids))
    run.Tokenizer,run.Pool=Tok,Emulated
    bench.subprocess.call=lambda cmd,**k:run.main(cmd[3:]) or 0
    rows=[bench.one('t','mini','abc',False,m,2) for m in ('seq1','batch1')]
    assert rows[0]['tokens']==rows[1]['tokens'] and rows[1]['prompt_tokens']==3
    assert load_json('bench-t-mini-batch1')['prefill_group']==40 and load_json('bench-t-mini-seq1')['prefill_group']==1
    assert abs(sum(rows[1]['prefill_stages'].values())-rows[1]['ttft'])<1e-6
    print('command line and benchmark bookkeeping ok')
    print('ok')
