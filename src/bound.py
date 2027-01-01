"""Offline future-aware bound, single-expert requests, demand admission with bypass.
The bound permits evicting any expert and even bypassing on a miss; the engine
must in practice reserve space for a group of ten simultaneous experts.
"""
import json
from pathlib import Path
def upper(tag='cold'):
    data=json.loads(Path(tag+'.json').read_text())
    trace=json.loads(Path(tag+'-trace.json').read_text())
    seq=[k for ks,src in trace for k in ks]
    offset=480*len(data['prompt'])
    later={}
    nxt=[len(seq)]*len(seq)
    for i in reversed(range(len(seq))):
        k=seq[i]
        nxt[i]=later.get(k,len(seq))
        later[k]=i
    results={}
    for cap in (data['capacity'],960,1440,1920,2400,3072):
        cache={}
        hits=0
        for i,k in enumerate(seq):
            if i>=offset and k in cache:hits+=1
            cache[k]=nxt[i]
            if len(cache)>cap:del cache[max(cache,key=cache.get)]
        results[cap]=dict(hits=hits,requests=len(seq)-offset,pct=100*hits/(len(seq)-offset))
    return results
if __name__=='__main__':
    stats=upper()
    Path('bound.json').write_text(json.dumps(stats,indent=2))
    print(stats)
