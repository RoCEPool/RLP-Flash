import json
from pathlib import Path
from collections import Counter
def load(s):return json.loads(Path(s+'.json').read_text())
def metrics(tag):
    data=load(tag)
    trace=load(tag+'-trace')
    prompt=len(data['prompt'])
    seen=set()
    rows=[]
    off=0
    for i,step in enumerate(data['rows']):
        n=48*(prompt if i==0 else 1)
        stats=Counter()
        for j,(keys,src) in enumerate(trace[off:off+n]):
            assert len(set(keys))==len(keys)==len(src)==10
            layer=j//(prompt if i==0 else 1)
            assert all(k//512==layer for k in keys)
            for k,s in zip(keys,src):
                stats[s]+=1
                stats['repeat']+=int(k in seen)
                seen.add(k)
        off+=n
        for k in ('gpu','dram','ssd','network'):
            assert stats[k]==step['requests'].get(k,0)
        assert sum(stats[k] for k in ('gpu','dram','ssd','network'))==n*10
        rows.append(stats)
    assert len(trace)==off and len(rows)==len(data['tokens'])
    total=sum(rows[1:],Counter())
    req=(len(rows)-1)*480
    assert req>0
    seconds=sum(r['seconds'] for r in data['rows'][1:])
    return dict(tag=tag,unique=len(seen),requests=req,counts=dict(total),
                vram_pct=total['gpu']*100/req,
                memory_pct=(total['gpu']+total['dram'])*100/req,
                local_pct=100-total['network']*100/req,
                within_run_repeat_pct=total['repeat']*100/req,
                ttft=data['rows'][0]['seconds'],decode_tps=(len(rows)-1)/seconds,
                uploaded_MB_per_step=6.291456*(req-total['gpu'])/(len(rows)-1),
                total_s=data['elapsed'],text=data['text'])
if __name__=='__main__':
    report=[metrics(s) for s in ('cold','local','warm','ram12')]
    assert len({r['text'] for r in report})==1
    print(json.dumps(report,indent=2))
    Path('summary.json').write_text(json.dumps(report,indent=2))
