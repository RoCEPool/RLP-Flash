"""Download every routed expert that is not packed yet, pack it on the GPU and append it to experts.pack.

Raw 6 MiB copies are not kept. Safe to stop and start again: experts already in the pack are skipped.
python fetch_all.py            all 24,576 experts
python fetch_all.py --limit N  at most N this time
"""
import argparse,json
from concurrent.futures import ThreadPoolExecutor,FIRST_COMPLETED,wait
from cache import *
from packing import pack,unpack,PACKED,QDIR
from store import Store
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--limit',type=int,default=1<<30)
    ap.add_argument('--threads',type=int,default=16)
    a=ap.parse_args()
    os.environ['RLP_KEEP_RAW']='0'
    os.environ.pop('RLP_OFFLINE',None)
    store=Store(QDIR,PACKED)
    todo=[k for k in range(48*512) if k not in store][:a.limit]
    print('packed',len(store),'to fetch',len(todo),'GB to download',round(len(todo)*E/1e9,1),flush=True)
    g=GPU()
    start=time.time()
    done=failed=0
    status=Path('fetch_all.json')
    def report(final=False):
        took=time.time()-start
        rate=done/max(took,1e-9)
        info=dict(packed=len(store),fetched=done,failed=failed,left=len(todo)-done-failed,seconds=round(took),experts_per_second=round(rate,2),
            MB_per_second=round(rate*6,1),minutes_left=round((len(todo)-done-failed)/max(rate,1e-9)/60,1),finished=final,time=time.strftime('%H:%M:%S'))
        status.write_text(json.dumps(info))
        print(json.dumps(info),flush=True)
    try:
        with ThreadPoolExecutor(a.threads) as th:
            queue=iter(todo)
            running={}
            def more():
                while len(running)<a.threads*3:
                    k=next(queue,None)
                    if k is None:return
                    running[th.submit(retrieve,k)]=k
            more()
            while running:
                for f in wait(running,return_when=FIRST_COMPLETED)[0]:
                    k=running.pop(f)
                    try:
                        b=pack(g,f.result()[0])
                        if done%500==0:
                            # Spot check: the packed expert must stay close to the BF16 source.
                            x=floats(f.result()[0])
                            rel=float(np.linalg.norm(unpack(b).ravel()-x)/np.linalg.norm(x))
                            if not rel<.25:raise ValueError(('quantization check',k,rel))
                        store.add(k,b)
                        done+=1
                    except Exception as e:
                        failed+=1
                        print('failed',k,type(e).__name__,str(e)[:120],flush=True)
                        if isinstance(e,(IOError,ValueError)) and 'reserve' in str(e):raise
                    if (done+failed)%200==0:report()
                more()
    finally:
        report(True)
        store.close()
        g.call('cuCtxDestroy_v2',g.ctx)
