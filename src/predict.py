"""How well can a layer's ten experts be guessed before its attention has run? Offline, default prompt, no behaviour change.

A: this layer's router applied to the layer input (attention skipped).
B: the experts the previous token used in this layer.
Writes predict.json with the share of the true ten found among the first k guesses.
"""
import json
from chat import start
from next import *
if __name__=='__main__':
    pool,tok,info=start('linear',4,0,False,True)
    try:
        net=Next(pool,batch=False)
        last={}
        found={f'{n}{k}':0 for n in 'ABU' for k in (10,12,16,24)}
        total=[0]
        cost=[0.]
        layer=net.layer
        def watched(l,x):
            p=f'model.layers.{l}.'
            t=time.perf_counter()
            r=get(p+'mlp.gate.weight')@norm(x,get(p+'post_attention_layernorm.weight'))
            a=np.argsort(-r)[:24].tolist()
            cost[0]+=time.perf_counter()-t
            out=layer(l,x)
            true=set(k%512 for k in pool.trace[-1][0])
            b=last.get(l,[])
            total[0]+=10
            for k in (10,12,16,24):
                found[f'A{k}']+=len(true&set(a[:k]))
                found[f'B{k}']+=len(true&set(b[:k]))
                u=list(dict.fromkeys([v for pair in zip(a,b+a) for v in pair]))[:k] if b else a[:k]
                found[f'U{k}']+=len(true&set(u))
            last[l]=[k%512 for k in pool.trace[-1][0]]
            return out
        net.layer=watched
        ids=tok.encode('The capital of France is').ids
        x=get('model.embed_tokens.weight')[ids]
        tokens=[]
        for i in range(12):
            h=net.forward(x)[-1]
            tokens.append(int(net.logits(h).argmax()))
            x=get('model.embed_tokens.weight')[[tokens[-1]]]
        out=dict(requests=total[0],recall={k:v/total[0] for k,v in found.items()},predict_seconds_per_token=cost[0]/(len(ids)+11),text=tok.decode(tokens))
        Path('predict.json').write_text(json.dumps(out,indent=2))
        print(json.dumps(out),flush=True)
    finally:
        pool.threads.shutdown(wait=False,cancel_futures=True)
        pool.close()
