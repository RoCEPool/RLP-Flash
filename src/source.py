import sys,os,struct,json,threading,time,shutil,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import urllib3
ROOT=Path(os.environ.get('RLP_CACHE', Path.home()/'.cache'/'rlp'/'9c7f2fbe')).expanduser().resolve()
BASE='https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/resolve/9c7f2fbe84465e40164a94cc16cd30b6999b0cc7/'
pool=urllib3.PoolManager(maxsize=16,timeout=urllib3.Timeout(connect=15,read=75),retries=False)
urls={}
def part(filename,start,size):
    for attempt in range(6):
        try:
            if filename not in urls or time.time()-urls[filename][1]>2400:
                r=pool.request('GET',BASE+filename,redirect=False,preload_content=False)
                url=r.headers.get('location','')
                r.close()
                if not url.startswith('https://'):raise ValueError(('redirect',r.status))
                urls[filename]=(url,time.time())
            end=start+size-1
            r=pool.request('GET',urls[filename][0],headers={'Range':f'bytes={start}-{end}'},preload_content=False,redirect=False)
            try:
                if r.status!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-{end}/'):
                    raise ValueError((r.status,r.headers.get('Content-Range')))
                b=r.read()
                if len(b)!=size:raise IOError(len(b))
                return b
            finally:r.close()
        except Exception as ex:
            print('retry',filename,start,attempt,type(ex).__name__,ex.args if isinstance(ex,ValueError) else '',flush=True)
            if attempt==5:raise RuntimeError('Range failure '+filename) from None
            urls.pop(filename,None)
            time.sleep(2**attempt)
def save(p,b):
    if shutil.disk_usage(ROOT).free<len(b)+9_000_000_000:raise IOError('Cache drive reserve')
    p.parent.mkdir(exist_ok=True,parents=True)
    temp=p.with_suffix('.partial')
    temp.write_bytes(b)
    temp.replace(p)
def header(f):
    p=ROOT/(f+'.head')
    if not p.exists():save(p,part(f,0,262144))
    b=p.read_bytes()
    n=int.from_bytes(b[:8],'little')
    if n>len(b)-8:raise ValueError(n)
    return {k:[f,8+n+v['data_offsets'][0],v['data_offsets'][1]-v['data_offsets'][0],v['shape'],v['dtype']] for k,v in json.loads(b[8:8+n]).items() if k!='__metadata__'}
def fetch(f,off,n,path):
    if not path.exists() or path.stat().st_size!=n:
        save(path,part(f,off,n))
    return path
def common(kv):
    f,entries=kv
    cur=[]
    def download(items):
        if not items:return
        if all((ROOT/k).exists() and (ROOT/k).stat().st_size==n for a,n,k in items):return
        s=items[0][0]
        b=part(f,s,items[-1][0]+items[-1][1]-s)
        for a,n,k in items:save(ROOT/k,b[a-s:a-s+n])
    for a,n,k in sorted(entries):
        if n>100_000_000:
            for start in range(0,n,32<<20):
                fetch(f,a+start,min(n-start,32<<20),ROOT/(k+'.'+str(start)))
            continue
        if cur and (cur[-1][0]+cur[-1][1]!=a or a-cur[0][0]>80_000_000):
            download(cur)
            cur=[]
        cur.append((a,n,k))
    download(cur)
    return f
if __name__=='__main__':
    ROOT.mkdir(parents=True,exist_ok=True)
    for remote, local in [('model.safetensors.index.json','index.json'),('tokenizer.json','tokenizer.json')]:
        if not Path(local).exists():
            import urllib.request
            with urllib.request.urlopen(BASE+remote, timeout=90) as response:
                payload=response.read()
            json.loads(payload)
            Path(local).write_bytes(payload)
    idx=json.loads(Path('index.json').read_text())
    with ThreadPoolExecutor(8) as th:
        allmeta={}
        for d in th.map(header,sorted(set(idx['weight_map'].values()))):allmeta.update(d)
        assert sum(v[2] for v in allmeta.values())==idx['metadata']['total_size']
        assert all(allmeta[k][0]==v for k,v in idx['weight_map'].items())
        meta={k:v for k,v in allmeta.items() if not k.startswith('mtp.')}
        assert all(v[4]=='BF16' for v in meta.values())
        print('active model bytes excluding MTP',sum(v[2] for v in meta.values()),flush=True)
        Path('meta.json').write_text(json.dumps(meta))
        grouped={}
        for k,(f,a,n,shape,dt) in meta.items():
            if '.experts.' not in k:grouped.setdefault(f,[]).append((a,n,k))
        for f in th.map(common,grouped.items()):print('ready',f,flush=True)

