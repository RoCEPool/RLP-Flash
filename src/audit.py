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
    ahead=d.get('prefetch',[])
    turn=0
    fresh=set()
    early=0
    for i,(keys,sources) in enumerate(trace):
        # Guesses uploaded before this request, replayed with the same eviction rule.
        while turn<len(ahead) and ahead[turn][0]==i:
            _,put,guesses=ahead[turn]
            turn+=1
            for j,key in enumerate(put):
                if key in cache:raise ValueError((i,key,'prefetch of a resident expert'))
                if len(cache)==cap:
                    gone=min(cache.keys()-set(guesses),key=lambda k:(priority[k],cache[k]))
                    del cache[gone]
                    fresh.discard(gone)
                cache[key]=i*10-1+j/100
                priority[key]=(i+d['bonus']*min(freq[key],3),-10-j)
                fresh.add(key)
        protect=set(keys)
        if i<pre and group>1:
            # Batch prefill keeps every expert of one kernel launch resident.
            a=i-i%prompt+(i%prompt)//group*group
            protect={k for row,_ in trace[a:min(a+group,i-i%prompt+prompt)] for k in row}
        for rank,(key,s) in enumerate(zip(keys,sources)):
            if ((key in cache)!=(s=='gpu')):raise ValueError((i,key,s))
            if i>=pre:hits+=int(s=='gpu')
            if key in fresh:
                fresh.discard(key)
                early+=int(i>=pre)
            if key not in cache:
                if len(cache)==cap:
                    gone=min(cache.keys()-protect,key=lambda k:(priority[k],cache[k]))
                    del cache[gone]
                    fresh.discard(gone)
                cache[key]=i*10+rank
            freq[key]+=1
            priority[key]=(i+d['bonus']*min(freq[key]-1,3),-rank)
        if i<len(ref):overlap+=len(set(keys).intersection(ref[i][0]))
    a=metrics(tag)
    assert len(d['validation'])==48 and max(d['validation'])<1e-4
    assert a['counts'].get('gpu',0)==hits
    assert turn==len(ahead)
    a.update(prefetch_hits=early,prefetch_uploads=sum(len(p) for _,p,_ in ahead),demand_gpu_pct=100*(hits-early)/a['requests'],gpu_hits=hits,pass70=10*hits>=7*a['requests'],gpu_slots=cap,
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
