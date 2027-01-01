"""Shared projection matrices, packed and evaluated on the GPU. One FP16 scale per 64 weights, INT4 or INT8 codes."""
from cache import *
# Matrices moved at each level, largest CPU cost first.
LEVELS={'none':[],
    'in':['linear_attn.in_proj_qkvz.weight'],
    'linear':['linear_attn.in_proj_qkvz.weight','linear_attn.out_proj.weight'],
    'all':['linear_attn.in_proj_qkvz.weight','linear_attn.out_proj.weight','self_attn.q_proj.weight','self_attn.o_proj.weight']}
def pack_np(v,bits):
    v=np.ascontiguousarray(v,np.float32).reshape(-1,64)
    if bits==8:
        s=(np.abs(v).max(1)/127).astype(np.float32)
        s=np.maximum(s,1e-6).astype(np.float16)
        q=np.clip(np.rint(v/s.astype(np.float32)[:,None]),-127,127).astype(np.int8)
        return s.tobytes()+q.tobytes()
    m=v[np.arange(len(v)),np.abs(v).argmax(1)]
    s=np.where(m==0,1,m*-.125).astype(np.float32)
    for _ in range(3):
        q=np.clip(np.rint(v/s[:,None]),-8,7)
        den=(q*q).sum(1)
        s=np.where(den>0,(v*q).sum(1)/np.where(den>0,den,1),s).astype(np.float32)
    q=(np.clip(np.rint(v/s[:,None]),-8,7)+8).astype(np.uint8)
    return s.astype(np.float16).tobytes()+(q[:,:32]|(q[:,32:]<<4)).tobytes()
def unpack_np(b,n,bits):
    scale=np.frombuffer(b,np.float16,n//64).astype(np.float32)[:,None]
    if bits==8:return (np.frombuffer(b,np.int8,offset=n//32).reshape(-1,64)*scale).ravel()
    d=np.frombuffer(b,np.uint8,offset=n//32).reshape(-1,32)
    return ((np.concatenate([d&15,d>>4],1).astype(np.float32)-8)*scale).ravel()
def size(n,bits):return n//32+n*bits//8
class Dense:
    def __init__(self,g,threads,level,bits):
        self.g,self.bits,self.level=g,bits,level
        self.folder=ROOT/f'dense-int{bits}-g64-v1'
        self.at={}
        self.samples={}
        self.seconds=0
        keys=[k for l in range(48) for n in LEVELS[level] for k in [f'model.layers.{l}.{n}'] if k in meta]
        for k,b in threads.map(self.packed,keys):
            d=g.alloc(len(b))
            g.call('cuMemcpyHtoD_v2',P(d),c.c_char_p(b),S(len(b)))
            self.at[k]=(d,*meta[k][3])
        if keys:
            self.hx,self.x=g.pin(g.batch*4096*4)
            self.hy,self.y=g.pin(g.batch*12288*4)
            self.dx,self.dy=g.alloc(g.batch*4096*4),g.alloc(g.batch*12288*4)
            self.fn=g.dense4 if bits==4 else g.dense8
    def packed(self,k):
        f=self.folder/k
        n=meta[k][2]//2
        if f.exists() and f.stat().st_size==size(n,self.bits):return k,f.read_bytes()
        b=pack_np(floats(raw(k)),self.bits)
        save(f,b)
        return k,b
    def mm(self,key,x):
        """x @ W.T for one or more rows of x."""
        g=self.g
        d,rows,cols=self.at[key]
        x=np.ascontiguousarray(x,np.float32).reshape(-1,cols)
        out=np.empty((len(x),rows),np.float32)
        tick=time.perf_counter()
        for a in range(0,len(x),g.batch):
            part=x[a:a+g.batch]
            n=len(part)
            c.memmove(self.x,part.ctypes.data,part.nbytes)
            # One blocking wait per call: copy in, launch and copy out are queued, then the context is synchronized.
            g.call('cuMemcpyHtoDAsync_v2',P(self.dx),P(self.x),S(part.nbytes),None)
            args=[P(d),P(self.dx),P(self.dy),I(cols),I(rows),I(rows*cols//64)]
            g.call('cuLaunchKernel',self.fn,rows//4,n,1,128,1,1,0,None,(P*6)(*[c.addressof(v) for v in args]),None)
            g.call('cuMemcpyDtoHAsync_v2',P(self.y),P(self.dy),S(n*rows*4),None)
            g.call('cuCtxSynchronize')
            c.memmove(out[a:a+n].ctypes.data,self.y,n*rows*4)
        self.seconds+=time.perf_counter()-tick
        name=key.split('.',3)[3]
        if name not in self.samples:self.samples[name]=(key,x[0].copy(),out[0].copy())
        return out
    def check(self):
        """After generation: the kernel against NumPy on the same packed weights, and the packed weights against BF16."""
        report={}
        for name,(key,x,got) in self.samples.items():
            d,rows,cols=self.at[key]
            ref=unpack_np(self.packed(key)[1],rows*cols,self.bits).reshape(rows,cols)@x
            kernel=float(np.linalg.norm(got-ref)/max(1e-10,np.linalg.norm(ref)))
            if not kernel<1e-4:raise ArithmeticError((key,kernel))
            full=floats(raw(key)).reshape(rows,cols)@x
            report[name]=dict(kernel_error=kernel,quantization_error=float(np.linalg.norm(got-full)/max(1e-10,np.linalg.norm(full))))
        return report
