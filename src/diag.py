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
    Path('diag.json').write_text(json.dumps(out,indent=2))
    print('kernels ok')
