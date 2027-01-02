"""Check the shared-matrix kernels on this GPU: kernel against NumPy on packed weights, packed weights against BF16."""
import json,sys
from next import *
from dense import Dense
from gpu import GPU
if __name__=='__main__':
    out={}
    with ThreadPoolExecutor(10) as th:
        g=GPU()
        try:
            x=get('model.embed_tokens.weight')[785]
            for bits in (8,4):
                d=Dense(g,th,'all',bits)
                for name in ('linear_attn.in_proj_qkvz.weight','linear_attn.out_proj.weight','self_attn.q_proj.weight','self_attn.o_proj.weight'):
                    key=next(k for k in d.at if k.endswith(name))
                    cols=d.at[key][2]
                    v=norm(np.resize(x,cols),0)
                    one=d.mm(key,v)
                    many=d.mm(key,np.stack([v,2*v,-v]))
                    assert np.allclose(many[0],one[0]) and np.allclose(many[1],2*one[0],rtol=1e-4,atol=1e-5) and np.allclose(many[2],-one[0])
                out[f'int{bits}']=d.check()
                print(bits,out[f'int{bits}'],flush=True)
        finally:g.call('cuCtxDestroy_v2',g.ctx)
    # Fused linear attention: the GPU against NumPy on the same packed weights, token by token, then as one batch, then after a rollback.
    from dense import unpack_np
    with ThreadPoolExecutor(10) as th:
        g=GPU()
        try:
            d=Dense(g,th,'fused',4)
            net=Next(type('P',(),{})(),False)
            rng=np.random.default_rng(0)
            worst={}
            for l in (0,1,46):
                p=f'model.layers.{l}.linear_attn.'
                win=unpack_np(d.packed(p+'in_proj_qkvz.weight')[1],12288*2048,4).reshape(12288,2048)
                wout=unpack_np(d.packed(p+'out_proj.weight')[1],2048*4096,4).reshape(2048,4096)
                w=lambda k:get(p+k)
                xs=[norm(rng.standard_normal(2048).astype(np.float32),0) for _ in range(5)]
                want=[wout@net.recur(l,win@x,w('in_proj_ba.weight')@x,w) for x in xs]
                d.zero()
                got=[d.linear(l,x)[0] for x in xs[:3]]
                saved=d.save()
                got+=[d.linear(l,x)[0] for x in xs[3:]]
                step=max(float(np.linalg.norm(a-b)/np.linalg.norm(b)) for a,b in zip(got,want))
                d.load(saved)
                again=[d.linear(l,x)[0] for x in xs[3:]]
                d.zero()
                batch=d.linear(l,np.stack(xs))
                worst[l]=dict(against_numpy=step,rollback=float(np.abs(np.array(again)-np.array(got[3:])).max()),batch=float(np.abs(batch-np.array(got)).max()/np.abs(batch).max()))
                print('fused layer',l,worst[l],flush=True)
                assert step<1e-3 and worst[l]['rollback']==0 and worst[l]['batch']<1e-5,worst[l]
            out['fused']=worst
        finally:g.call('cuCtxDestroy_v2',g.ctx)
    Path('diag.json').write_text(json.dumps(out,indent=2))
    print('kernels ok')
