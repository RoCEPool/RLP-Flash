"""Shared projection matrices, packed and evaluated on the GPU. One FP16 scale per 64 weights, INT4 or INT8 codes."""
from cache import *
# Matrices moved at each level, largest CPU cost first.
LEVELS={'none':[],
    'in':['linear_attn.in_proj_qkvz.weight'],
    'linear':['linear_attn.in_proj_qkvz.weight','linear_attn.out_proj.weight'],
    # fused: the same two matrices as linear, and the recurrence between them also runs on the GPU.
    'fused':['linear_attn.in_proj_qkvz.weight','linear_attn.out_proj.weight'],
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
        self.fused=level=='fused'
        if self.fused:self.fuse()
    def fuse(self):
        """Per linear-attention layer on the GPU: convolution history, recurrent state and the small FP32 tensors the recurrence reads."""
        g=self.g
        self.layers=[l for l in range(48) if (l+1)%4]
        self.index={l:i for i,l in enumerate(self.layers)}
        n=len(self.layers)
        def device(a):
            a=np.ascontiguousarray(a,np.float32)
            d=g.alloc(a.nbytes)
            g.call('cuMemcpyHtoD_v2',P(d),P(a.ctypes.data),S(a.nbytes))
            return d
        def w(k):return np.stack([get(f'model.layers.{l}.linear_attn.{k}') for l in self.layers])
        self.cw=device(w('conv1d.weight')[:,:,0])
        self.baw=device(w('in_proj_ba.weight'))
        self.A,self.dt,self.nw=device(w('A_log')),device(w('dt_bias')),device(w('norm.weight'))
        self.conv=g.alloc(n*8192*16)
        self.S=g.alloc(n*32*128*128*4)
        self.dq,self.dba,self.dco=self.dy,g.alloc(g.batch*64*4),g.alloc(8192*4)
        self.dh,self.dout=g.alloc(g.batch*4096*4),g.alloc(g.batch*2048*4)
        self.zero()
    def zero(self):
        g,n=self.g,len(self.layers)
        g.call('cuMemsetD32_v2',P(self.conv),0,S(n*8192*4))
        g.call('cuMemsetD32_v2',P(self.S),0,S(n*32*128*128))
    def save(self):
        """Copies of the convolution history and recurrent state, for a rollback."""
        n=len(self.layers)
        conv,state=np.empty((n,8192,4),np.float32),np.empty((n,32,128,128),np.float32)
        self.g.call('cuMemcpyDtoH_v2',P(conv.ctypes.data),P(self.conv),S(conv.nbytes))
        self.g.call('cuMemcpyDtoH_v2',P(state.ctypes.data),P(self.S),S(state.nbytes))
        return conv,state
    def load(self,saved):
        conv,state=saved
        self.g.call('cuMemcpyHtoD_v2',P(self.conv),P(conv.ctypes.data),S(conv.nbytes))
        self.g.call('cuMemcpyHtoD_v2',P(self.S),P(state.ctypes.data),S(state.nbytes))
    def linear(self,l,x):
        """Linear attention of layer l for the rows of x, in order: projection, recurrence, projection. One wait per batch."""
        g,i=self.g,self.index[l]
        p=f'model.layers.{l}.linear_attn.'
        win,wout=self.at[p+'in_proj_qkvz.weight'][0],self.at[p+'out_proj.weight'][0]
        x=np.ascontiguousarray(x,np.float32).reshape(-1,2048)
        out=np.empty((len(x),2048),np.float32)
        tick=time.perf_counter()
        def launch(fn,grid,block,*args):
            g.call('cuLaunchKernel',fn,grid[0],grid[1],1,block,1,1,0,None,(P*len(args))(*[c.addressof(v) for v in args]),None)
        for a in range(0,len(x),g.batch):
            part=x[a:a+g.batch]
            n=len(part)
            c.memmove(self.x,part.ctypes.data,part.nbytes)
            g.call('cuMemcpyHtoDAsync_v2',P(self.dx),P(self.x),S(part.nbytes),None)
            launch(self.fn,(3072,n),128,P(win),P(self.dx),P(self.dq),I(2048),I(12288),I(12288*2048//64))
            launch(g.small,(1,n),64,P(self.baw+i*64*2048*4),P(self.dx),P(self.dba),I(2048))
            for t in range(n):
                launch(g.conv,(64,1),128,P(self.dq),P(self.conv+i*8192*16),P(self.cw+i*8192*16),P(self.dco),I(t))
                launch(g.state,(32,1),128,P(self.dco),P(self.dba),P(self.dq),P(self.S+i*32*128*128*4),P(self.A+i*128),P(self.dt+i*128),P(self.nw+i*512),P(self.dh),I(t))
            launch(self.fn,(512,n),128,P(wout),P(self.dh),P(self.dout),I(4096),I(2048),I(2048*4096//64))
            g.call('cuMemcpyDtoHAsync_v2',P(self.y),P(self.dout),S(n*2048*4),None)
            g.call('cuCtxSynchronize')
            c.memmove(out[a:a+n].ctypes.data,self.y,n*2048*4)
        self.seconds+=time.perf_counter()-tick
        return out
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
