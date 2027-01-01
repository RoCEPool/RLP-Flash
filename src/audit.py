"""Audit actual requests from an initially empty GPU cache, with no speculative hits."""
from metrics import *
import sys
def audit(tag):
    d=load(tag)
    trace=load(tag+'-trace')
    cache={}
    priority={}
    freq=Counter()
    cap=d['capacity']
    base=Path(__file__).resolve().parents[1]/'results/v0.5'
    baseline=load(str(base/'cold'))
    ref=load(str(base/'cold-trace'))
    pre=48*len(d['prompt'])
    hits=0
    overlap=0
    prompt=len(d['prompt'])
    group=d.get('prefill_group',1)
    for i,(keys,sources) in enumerate(trace):
        protect=set(keys)
        if i<pre and group>1:
            # Batch prefill keeps every expert of one kernel launch resident.
            a=i-i%prompt+(i%prompt)//group*group
            protect={k for row,_ in trace[a:min(a+group,i-i%prompt+prompt)] for k in row}
        for rank,(key,s) in enumerate(zip(keys,sources)):
            if ((key in cache)!=(s=='gpu')):raise ValueError((i,key,s))
            if i>=pre:hits+=int(s=='gpu')
            if key not in cache:
                if len(cache)==cap:
                    del cache[min(cache.keys()-protect,key=lambda k:(priority[k],cache[k]))]
                cache[key]=i*10+rank
            freq[key]+=1
            priority[key]=(i+d['bonus']*min(freq[key]-1,3),-rank)
        if i<len(ref):overlap+=len(set(keys).intersection(ref[i][0]))
    a=metrics(tag)
    assert len(d['validation'])==48 and max(d['validation'])<1e-4
    assert a['counts'].get('gpu',0)==hits
    a.update(gpu_hits=hits,pass70=10*hits>=7*a['requests'],gpu_slots=cap,
        max_kernel_error=max(d['validation']),weight_uploads=a['requests']-hits,
        explicit_cuda_bytes=d['explicit_cuda_bytes'],pack_count=d['pack_count'],
        same_prompt=d['prompt']==baseline['prompt'],same_tokens=d['tokens']==baseline['tokens'],
        same_position_overlap=overlap/(len(trace)*10),
        prefill_gpu_pct=100*d['rows'][0]['requests'].get('gpu',0)/(pre*10),
        all_gpu_pct=100*(hits+d['rows'][0]['requests'].get('gpu',0))/(len(trace)*10))
    return a
if __name__=='__main__':
    result=[audit(tag) for tag in sys.argv[1:]]
    print(json.dumps(result,indent=2))
    Path('summary.json').write_text(json.dumps(result,indent=2))
