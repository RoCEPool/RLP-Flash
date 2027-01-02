"""RLP streaming inference for Qwen3-Next-80B-A3B-Instruct, BF16 shared and INT4 routed weights, FP32 arithmetic."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
os.environ.setdefault('OMP_NUM_THREADS','4')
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
def preload(threads,skip=()):
    """Read and widen every shared tensor up front, in parallel, so the first token does not wait for them one layer at a time."""
    t=time.perf_counter()
    list(threads.map(get,[k for k in meta if '.experts.' not in k and k not in skip]))
    return time.perf_counter()-t
class Next:
    def __init__(self,pool,batch=True):
        self.pool=pool
        self.batch=batch
        self.dense=getattr(pool,'dense',None)
        # With the recurrence on the GPU its state lives there, and a new decoder starts it from zero.
        self.fused=bool(self.dense and getattr(self.dense,'fused',False))
        if self.fused:self.dense.zero()
        self.conv=np.zeros((48,8192,4),np.float32)
        self.state=np.zeros((48,32,128,128),np.float32)
        self.kv=[[] for _ in range(48)]
        self.routes=[]
    def mv(self,key,x):
        """W @ x, on the GPU when the matrix lives there."""
        if self.dense and key in self.dense.at:return self.dense.mm(key,x)[0]
        return get(key)@x
    def mm(self,key,x):
        if self.dense and key in self.dense.at:return self.dense.mm(key,x)
        return x@get(key).T
    def linear(self,l,x,p):
        if self.fused:return self.dense.linear(l,x)[0]
        def w(k):return get(p+'linear_attn.'+k)
        return self.mv(p+'linear_attn.out_proj.weight',self.recur(l,self.mv(p+'linear_attn.in_proj_qkvz.weight',x),w('in_proj_ba.weight')@x,w))
    def recur(self,l,qkvz,ba,w):
        q,k,v,z=np.split(qkvz.reshape(16,-1),[128,256,512],1)
        b,a=np.split(ba.reshape(16,4),2,1)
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
        return y.ravel()
    def linear_batch(self,l,x,p):
        if self.fused:return self.dense.linear(l,x)
        def w(k):return get(p+'linear_attn.'+k)
        qkvz=self.mm(p+'linear_attn.in_proj_qkvz.weight',x)
        ba=x@w('in_proj_ba.weight').T
        y=np.stack([self.recur(l,a,b,w) for a,b in zip(qkvz,ba)])
        return self.mm(p+'linear_attn.out_proj.weight',y)
    def attention_batch(self,l,x,p):
        def w(k):return get(p+'self_attn.'+k+'.weight')
        n,old=len(x),len(self.kv[l])
        q,g=np.split(self.mm(p+'self_attn.q_proj.weight',x).reshape(n,16,512),2,axis=2)
        k=(x@w('k_proj').T).reshape(n,2,256)
        v=(x@w('v_proj').T).reshape(n,2,256)
        t=(old+np.arange(n,dtype=np.float32))[:,None,None]*(10000000.**(-np.arange(32,dtype=np.float32)/32))
        def rope(y):
            a,b=y[...,:32].copy(),y[...,32:64].copy()
            y[...,:32]=a*np.cos(t)-b*np.sin(t)
            y[...,32:64]=b*np.cos(t)+a*np.sin(t)
            return y
        q=rope(norm(q,w('q_norm'))).reshape(n,2,8,256)
        k=rope(norm(k,w('k_norm')))
        self.kv[l].extend(zip(k,v))
        keys,vals=np.array(self.kv[l]).transpose(1,0,2,3)
        y=np.empty((n,2,8,256),np.float32)
        for a in range(0,n,256):
            m=min(n,a+256)-a
            # Token i attends to positions 0..old+i.
            hide=np.arange(len(keys))[None,:]>(old+a+np.arange(m))[:,None]
            for h in range(2):
                s=(q[a:a+m,h].reshape(m*8,256)@keys[:,h].T).reshape(m,8,-1)/16
                s[np.broadcast_to(hide[:,None,:],s.shape)]=-np.inf
                y[a:a+m,h]=(soft(s).reshape(m*8,-1)@vals[:,h]).reshape(m,8,256)
        return self.mm(p+'self_attn.o_proj.weight',(y.reshape(n,16,256)*sig(g)).reshape(n,-1))
    def layer_batch(self,l,x):
        """All prompt tokens of one layer. Each weight matrix is read once for the whole prompt."""
        p=f'model.layers.{l}.'
        u=norm(x,get(p+'input_layernorm.weight'))
        x=x+(self.attention_batch(l,u,p) if (l+1)%4==0 else self.linear_batch(l,u,p))
        u=norm(x,get(p+'post_attention_layernorm.weight'))
        def w(k):return get(p+'mlp.'+k+'.weight')
        r=u@w('gate').T
        ids=np.argsort(-r,axis=1)[:,:10]
        weights=soft(np.take_along_axis(r,ids,1))
        out=self.pool.step_batch(l,ids,np.ascontiguousarray(u,np.float32))
        shared=(silu(u@w('shared_expert.gate_proj').T)*(u@w('shared_expert.up_proj').T))@w('shared_expert.down_proj').T
        x=x+np.einsum('te,ted->td',weights,out)+sig(u@w('shared_expert_gate').reshape(-1))[:,None]*shared
        if not np.isfinite(x).all():raise ArithmeticError(l)
        return x.astype(np.float32,copy=False)
    def attention(self,l,x,p):
        def w(k):return get(p+'self_attn.'+k+'.weight')
        q,g=np.split(self.mv(p+'self_attn.q_proj.weight',x).reshape(16,512),2,axis=1)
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
        return self.mv(p+'self_attn.o_proj.weight',y.ravel())
    def layer(self,l,x):
        p=f'model.layers.{l}.'
        ahead=getattr(self.pool,'ahead',0)
        if ahead:
            # The router applied to the layer input finds most of the ten experts before attention has run.
            r=get(p+'mlp.gate.weight')@norm(x,get(p+'post_attention_layernorm.weight'))
            self.pool.prefetch(l,np.argpartition(-r,ahead)[:ahead])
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
    def forward(self,x,log=None):
        """Run the new tokens in x through every layer on top of the state left by earlier tokens."""
        for l in range(48):
            if self.batch and len(x)>1:x=self.layer_batch(l,x)
            else:x=np.stack([self.layer(l,t) for t in x])
            if log and l%4==3:log(l)
        return x
    def logits(self,h):return get('lm_head.weight')@norm(h,get('model.norm.weight'))
    def snapshot(self):
        """State after the tokens seen so far. Attention keys and values only grow, so their length is enough."""
        return len(self.kv[3]),self.conv.copy(),self.state.copy(),self.dense.save() if self.fused else None
    def restore(self,snap):
        n,conv,state,device=snap
        if self.fused:self.dense.load(device)
        self.conv[:]=conv
        self.state[:]=state
        for kv in self.kv:del kv[n:]
    def generate(self,ids,n,tag,tokenizer):
        pool=self.pool
        load=preload(pool.threads,self.dense.at if self.dense else ())
        print('shared weights loaded',round(load,2),flush=True)
        embed=get('model.embed_tokens.weight')
        head=get('lm_head.weight')
        x=embed[ids]
        start=time.perf_counter()
        result=[]
        rows=[]
        size=sum(m[2] for m in meta.values())
        for i in range(n):
            before=pool.stats.copy()
            spent=pool.seconds.copy()
            sent=getattr(pool,'ahead_count',{}).get('uploads',0)
            shared=self.dense.seconds if self.dense else 0
            tick=time.perf_counter()
            x=self.forward(x,lambda l:print('step',i,'layer',l+1,dict(pool.stats),'seconds',round(time.perf_counter()-tick,2),flush=True))
            mark=time.perf_counter()
            logits=head@norm(x[-1],get('model.norm.weight'))
            token=int(logits.argmax())
            result.append(token)
            seconds=time.perf_counter()-tick
            # Where the step went. cpu is attention, routing and shared experts: the step minus the other stages.
            stages={k:pool.seconds[k]-spent[k] for k in ('read','pack','upload','gpu','prefetch')}
            if self.dense:
                stages['dense']=self.dense.seconds-shared
            stages['head']=time.perf_counter()-mark
            stages['cpu']=seconds-sum(stages.values())
            row=dict(step=i,token=token,seconds=seconds,requests=dict(pool.stats-before),
                     prefetched=getattr(pool,'ahead_count',{}).get('uploads',0)-sent,top5=np.argsort(-logits)[:5].tolist(),top5_logits=np.sort(logits)[:-6:-1].tolist(),stages=stages)
            rows.append(row)
            report=dict(gpu=pool.g.name,capacity=pool.capacity,dram_slots=len(pool.host),model_bytes=size,
                load_seconds=load,prompt=ids,tokens=result,text=tokenizer.decode(result),rows=rows,elapsed=time.perf_counter()-start)
            Path(tag+'.json').write_text(json.dumps(report,indent=2))
            Path(tag+'-trace.json').write_text(json.dumps(pool.trace))
            print('generated',i,token,repr(report['text']),row,flush=True)
            if token in [151643,151645]:break
            x=embed[[token]]
        return report

