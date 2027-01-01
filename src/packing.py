from gpu import GPU,P,S,c,np
from source import ROOT,save
from pathlib import Path
import hashlib
PACKED=1671168
QDIR=ROOT/'int4-g64-v1'
def pack(g,b):
    assert len(b)==6291456
    g.call('cuMemcpyHtoD_v2',P(g.x),c.c_char_p(b),S(len(b)))
    args=[P(g.x),P(g.y)]
    g.call('cuLaunchKernel',g.fn,12288,1,1,128,1,1,0,None,(P*2)(*[c.addressof(v) for v in args]),None)
    dst=c.create_string_buffer(PACKED)
    g.call('cuMemcpyDtoH_v2',dst,P(g.y),S(PACKED))
    return dst.raw

def unpack(b):
    scale=np.frombuffer(b,dtype=np.float16,count=49152).astype(np.float32)
    data=np.frombuffer(b,dtype=np.uint8,offset=98304).reshape(-1,32)
    return ((np.concatenate([data&15,data>>4],1).astype(np.float32)-8)*scale[:,None]).reshape(3,-1)

if __name__=='__main__':
    g=GPU()
    QDIR.mkdir(exist_ok=True)
    print(g.name,g.free(),flush=True)
    try:
        for i,p in enumerate(sorted((ROOT/'experts').iterdir())):
            if not p.name.isdigit():continue
            out=QDIR/p.name
            if out.exists() and out.stat().st_size==PACKED:continue
            raw=p.read_bytes()
            b=pack(g,raw)
            if not i%200:
                x=(np.frombuffer(raw,np.uint16).astype(np.uint32)<<16).view(np.float32)
                y=unpack(b).ravel()
                rel=np.linalg.norm(y-x)/np.linalg.norm(x)
                print(i,p.name,rel,flush=True)
                if not rel<0.25:raise ValueError('quantization check')
            save(out,b)
    finally:g.call('cuCtxDestroy_v2',g.ctx)
