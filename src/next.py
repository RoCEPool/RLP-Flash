"""RLP streaming inference for Qwen3-Next-80B-A3B-Instruct, BF16 weights, FP32 arithmetic."""
import os
os.environ['OPENBLAS_NUM_THREADS']='4'
os.environ['OMP_NUM_THREADS']='4'
from cache import *
from tokenizers import Tokenizer
import argparse,functools
get=functools.lru_cache(None)(get)
def sig(x):return 1/(1+np.exp(-np.clip(x,-80,80)))
def silu(x):return x*sig(x)
def norm(x,weight):
    return x*(1+weight)/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-6)
def soft(x):
    v=np.exp(x-np.max(x,axis=-1,keepdims=True))
    return v/v.sum(axis=-1,keepdims=True)
def unit(x):return x/np.sqrt((x*x).sum(-1,keepdims=True)+1e-6)
class Next:
    def __init__(self,pool):
        self.pool=pool
        self.conv=np.zeros((48,8192,4),np.float32)
        self.state=np.zeros((48,32,128,128),np.float32)
        self.kv=[[] for _ in range(48)]
        self.routes=[]
    def linear(self,l,x,p):
        def w(k):return get(p+'linear_attn.'+k)
        q,k,v,z=np.split((w('in_proj_qkvz.weight')@x).reshape(16,-1),[128,256,512],1)
        b,a=np.split((w('in_proj_ba.weight')@x).reshape(16,4),2,1)
        c=self.conv[l]
        c[:,:3]=c[:,1:].copy()
        c[:,3]=np.concatenate([q.ravel(),k.ravel(),v.ravel()])
        q,k,v=np.split(silu((c*w('conv1d.weight')[:,0]).sum(1)),[2048,4096])
        q,k=[np.repeat(unit(t.reshape(16,128)),2,axis=0) for t in (q,k)]
        decay=np.exp(-np.exp(w('A_log'))*np.logaddexp(0,a.ravel()+w('dt_bias')))
        state=self.state[l]
        state*=decay[:,None,None]
        delta=(v.reshape(32,128)-np.einsum('hij,hi->hj',state,k))*sig(b.reshape(32,1))
        state+=k[:,:,None]*delta[:,None,:]
        y=np.einsum('hij,hi->hj',state,q)*np.float32(128**-.5)
        y=y/np.sqrt(np.mean(y*y,axis=-1,keepdims=True)+1e-6)*w('norm.weight')*silu(z.reshape(32,128))
        return w('out_proj.weight')@y.ravel()
    def attention(self,l,x,p):
        def w(k):return get(p+'self_attn.'+k+'.weight')
        q,g=np.split((w('q_proj')@x).reshape(16,512),2,axis=1)
        k=(w('k_proj')@x).reshape(2,256)
        v=(w('v_proj')@x).reshape(2,256)
        t=len(self.kv[l])*(10000000.**(-np.arange(32,dtype=np.float32)/32))
        def rope(y):
            a,b=y[:,:32].copy(),y[:,32:64].copy()
            y[:,:32]=a*np.cos(t)-b*np.sin(t)
            y[:,32:64]=b*np.cos(t)+a*np.sin(t)
            return y
        q=rope(norm(q,w('q_norm'))).reshape(2,8,256)
        self.kv[l].append((rope(norm(k,w('k_norm'))),v))
        keys,vals=np.array(self.kv[l]).transpose(1,0,2,3)
        scores=soft(np.einsum('hgd,shd->hgs',q,keys)/16)
        y=np.einsum('hgs,shd->hgd',scores,vals).reshape(16,256)*sig(g)
        return w('o_proj')@y.ravel()
    def layer(self,l,x):
        p=f'model.layers.{l}.'
        u=norm(x,get(p+'input_layernorm.weight'))
        x=x+(self.attention(l,u,p) if (l+1)%4==0 else self.linear(l,u,p))
        u=norm(x,get(p+'post_attention_layernorm.weight'))
        def w(k):return get(p+'mlp.'+k+'.weight')
        r=w('gate')@u
        ids=np.argsort(-r)[:10]
        weights=soft(r[ids])
        out=self.pool.step(l,ids,u)
        shared=w('shared_expert.down_proj')@(silu(w('shared_expert.gate_proj')@u)*(w('shared_expert.up_proj')@u))
        x=x+weights@out+sig(w('shared_expert_gate')@u)*shared
        if not np.isfinite(x).all():raise ArithmeticError(l)
        return x
    def generate(self,ids,n,tag,tokenizer):
        pool=self.pool
        embed=get('model.embed_tokens.weight')
        head=get('lm_head.weight')
        x=embed[ids]
        start=time.perf_counter()
        result=[]
        rows=[]
        for i in range(n):
            before=pool.stats.copy()
            tick=time.perf_counter()
            for l in range(48):
                x=np.stack([self.layer(l,t) for t in x])
                if l%4==3:
                    print('step',i,'layer',l+1,dict(pool.stats),'seconds',round(time.perf_counter()-tick,2),flush=True)
            logits=head@norm(x[-1],get('model.norm.weight'))
            token=int(logits.argmax())
            result.append(token)
            row=dict(step=i,token=token,seconds=time.perf_counter()-tick,requests=dict(pool.stats-before),
                     top5=np.argsort(-logits)[:5].tolist())
            rows.append(row)
            report=dict(gpu=pool.g.name,capacity=pool.capacity,dram_slots=pool.limit,model_bytes=sum(m[2] for m in meta.values()),
                prompt=ids,tokens=result,text=tokenizer.decode(result),rows=rows,elapsed=time.perf_counter()-start)
            Path(tag+'.json').write_text(json.dumps(report,indent=2))
            Path(tag+'-trace.json').write_text(json.dumps(pool.trace))
            print('generated',i,token,repr(report['text']),row,flush=True)
            if token in [151643,151645]:break
            x=embed[[token]]
        return report
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tokens',type=int,default=12)
    ap.add_argument('--prompt',default='The capital of France is')
    ap.add_argument('--tag',default='first')
    ap.add_argument('--ram',type=int,default=24)
    a=ap.parse_args()
    tokenizer=Tokenizer.from_file('tokenizer.json')
    ids=tokenizer.encode(a.prompt).ids
    with ThreadPoolExecutor(12) as threads:
        p=ExpertPool(threads,a.ram)
        try:Next(p).generate(ids,a.tokens,a.tag,tokenizer)
        finally:p.close()
