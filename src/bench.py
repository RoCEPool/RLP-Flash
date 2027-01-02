"""Prefill A/B and multi-prompt benchmark. Run from src after the default prompt has been cached.

python bench.py             default prompt offline (0.6 prefill against batch prefill, twice), then three more prompts online
python bench.py --long      also a long passage. Downloads many experts: check free disk space and bandwidth first
Writes bench-<time>.json and bench-<time>.md next to the per-run reports.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from audit import audit,load
LONG=("The Rhine rises in the Swiss Alps and flows north through Lake Constance. It forms part of the border between "
"Switzerland and Germany, then between Germany and France, before crossing the Rhineland and the Netherlands to reach "
"the North Sea. Barges have carried coal, ore, grain and chemicals along it since the nineteenth century, when engineers "
"straightened long stretches of the upper river to shorten the route and reduce flooding. The straightening also made "
"the current faster and cut the river deeper into its bed, which lowered the water table in the surrounding farmland. "
"Cities such as Basel, Strasbourg, Mainz, Cologne and Rotterdam grew up along its banks. In dry summers the water level "
"at the gauge in Kaub can fall so low that loaded ships cannot pass, and factories upstream must reduce their output. "
"After a chemical spill near Basel in 1986 killed fish for hundreds of kilometres, the countries along the river agreed "
"on a joint programme to clean it, and salmon have since returned to some tributaries.\n\n"
"Question: Why did straightening the upper Rhine lower the water table in nearby farmland? Answer:")
PROMPTS=[('capital','The capital of France is',False),
    ('sky','Explain in one sentence why the sky is blue.',True),
    ('code','Write a Python function that reverses a string.',True),
    ('tokyo','日本の首都はどこですか。',True)]
def one(stamp,name,prompt,online,mode,tokens,extra=(),env=None):
    tag=f'bench-{stamp}-{name}-{mode}'
    text=Path(tag+'.prompt.txt')
    text.write_text(prompt,encoding='utf-8')
    cmd=[sys.executable,'-B','run.py','--tag',tag,'--prompt-file',str(text),'--tokens',str(tokens),'--prefill','seq' if mode.startswith('seq') else 'batch']
    if online:cmd.append('--online')
    cmd+=extra
    with open(tag+'.log','w',encoding='utf-8') as log:
        code=subprocess.call(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,**(env or {})})
    if code:raise RuntimeError(f'{tag} failed, see {tag}.log')
    a,d=audit(tag),load(tag)
    first=d['rows'][0]
    decode={k:sum(r['stages'][k] for r in d['rows'][1:])/max(1,len(d['rows'])-1) for k in first['stages']}
    return dict(tag=tag,prompt=name,prompt_tokens=len(d['prompt']),mode=mode,online=online,ttft=a['ttft'],load=d['load_seconds'],
        prefill_tokens_per_s=len(d['prompt'])/a['ttft'],prefill_stages=first['stages'],prefill_requests=first['requests'],
        decode_tps=a['decode_tps'],decode_stages_per_token=decode,gpu_hit_pct=a['vram_pct'],
        upload_MB_per_token=a['uploaded_MB_per_step'],slots=d['capacity'],dense_check=d.get('dense_check',{}),prefetch_hits=a['prefetch_hits'],prefetch_uploads=a['prefetch_uploads'],
        demand_gpu_pct=a['demand_gpu_pct'],prefetch_count=d.get('prefetch_count',{}),
        top1=[r['top5_logits'][0] for r in d['rows']],margin=[r['top5_logits'][0]-r['top5_logits'][1] for r in d['rows']],packs=a['pack_count'],tokens=d['tokens'],text=d['text'])
# Quantized shared matrices change some routes, so the first pass may fetch experts. The limit keeps that to about 2 GB a run.
# Three passes each, because single runs on a laptop in use varied by a quarter.
SWEEP=[(f'{n}-{i}',e,True,{'RLP_MAX_FETCH':'300'}) for i in (1,2,3) for n,e in (('slots-all',['--cap','0']),
    ('linear-int4',['--cap','0','--dense','linear']),('linear-int8',['--cap','0','--dense','linear','--dense-bits','8']))]
def sweep(stamp,tokens):
    """GPU memory split between expert slots and shared matrices, default prompt, offline."""
    rows=[]
    lines=['| Config | Slots | Load (s) | First token (s) | Decode tokens/s | cpu | dense | gpu | GPU hits | MB/token | New experts | Same tokens | Top-1 logit drift | Smallest margin | Quantization error |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|']
    for name,extra,online,env in SWEEP:
        print('running',name,flush=True)
        try:r=one(stamp,'capital','The capital of France is',online,'batch-'+name,tokens,extra,env)
        except Exception as e:
            print('failed',name,e,flush=True)
            lines.append(f'| {name} | failed: {e} |')
            continue
        rows.append(r)
        base,s=rows[0],r['decode_stages_per_token']
        same=r['tokens']==base['tokens']
        drift=max(abs(a-b) for a,b in zip(r['top1'],base['top1'])) if same else float('nan')
        q=', '.join(f"{k.split('.')[-2]} {v['quantization_error']:.3f}" for k,v in r['dense_check'].items()) or '-'
        lines.append(f"| {name} | {r['slots']} | {r['load']:.2f} | {r['ttft']:.2f} | {r['decode_tps']:.3f} | {s['cpu']:.3f} | {s.get('dense',0):.3f} | {s['gpu']:.3f} | {r['gpu_hit_pct']:.2f}% | {r['upload_MB_per_token']:.1f} | {r['packs']} | {'yes' if same else 'NO'} | {drift:.3f} | {min(r['margin']):.3f} | {q} |")
        print(lines[-1],flush=True)
        Path(f'sweep-{stamp}.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
        Path(f'sweep-{stamp}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
def ahead(stamp,tokens):
    """Prefetch guesses per layer, speed profile, expert pack in RAM, default prompt offline. Four runs each."""
    import statistics
    rows={}
    # The laptop alternates between a faster and a slower state from run to run, so each pass uses a different order.
    for i,order in enumerate(((0,10,12,16),(12,16,0,10),(10,0,16,12),(16,12,10,0)),1):
        for k in order:
            print('running prefetch',k,i,flush=True)
            r=one(stamp,'capital','The capital of France is',False,f'batch-ahead{k}-{i}',tokens,['--cap','0','--dense','linear','--warm','--prefetch',str(k)])
            rows.setdefault(k,[]).append(r)
            Path(f'ahead-{stamp}.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    med=lambda v,f:statistics.median(f(r) for r in v)
    lines=['| Guesses per layer | Decode tokens/s, four runs | Median | On the GPU when asked | Without counting guesses | Guesses uploaded per token | Used | Expert MB/token | cpu | prefetch | upload | gpu | Same tokens |','|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for k,v in sorted(rows.items()):
        r=v[0]
        steps=len(r['tokens'])-1
        used=f"{100*r['prefetch_hits']/r['prefetch_uploads']:.0f}%" if r['prefetch_uploads'] else '-'
        s=lambda key:med(v,lambda x:x['decode_stages_per_token'].get(key,0))
        lines.append(f"| {k} | {', '.join(f'{x['decode_tps']:.2f}' for x in v)} | {med(v,lambda x:x['decode_tps']):.2f} | {r['gpu_hit_pct']:.2f}% | {r['demand_gpu_pct']:.2f}% | "
            f"{r['prefetch_count'].get('uploads',0)/(steps+1):.0f} | {used} | {r['upload_MB_per_token']:.1f} | {s('cpu'):.3f} | {s('prefetch'):.3f} | {s('upload'):.3f} | {s('gpu'):.3f} | "
            f"{'yes' if all(x['tokens']==rows[0][0]['tokens'] for x in v) else 'NO'} |")
    Path(f'ahead-{stamp}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
def fused(stamp,tokens):
    """Recurrence on the CPU (linear) against on the GPU (fused). Orders alternate because the laptop alternates between two speeds."""
    import statistics
    rows={}
    for i,order in enumerate((('linear','fused'),('fused','linear'),('fused','linear'),('linear','fused')),1):
        for level in order:
            print('running',level,i,flush=True)
            rows.setdefault(level,[]).append(one(stamp,'capital','The capital of France is',False,f'batch-{level}-{i}',tokens,['--cap','0','--dense',level,'--warm']))
            Path(f'fused-{stamp}.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
    med=lambda v,f:statistics.median(f(r) for r in v)
    lines=['| Recurrence | Slots | Decode tokens/s, four runs | Median | First token (s) | Load (s) | GPU hits | Expert MB/token | cpu | shared kernels | expert kernels | upload | Same tokens |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for level,v in rows.items():
        r=v[0]
        s=lambda key:med(v,lambda x:x['decode_stages_per_token'].get(key,0))
        lines.append(f"| {level} | {r['slots']} | {', '.join(f'{x['decode_tps']:.2f}' for x in v)} | {med(v,lambda x:x['decode_tps']):.2f} | {med(v,lambda x:x['ttft']):.2f} | {med(v,lambda x:x['load']):.2f} | "
            f"{r['gpu_hit_pct']:.2f}% | {r['upload_MB_per_token']:.1f} | {s('cpu'):.3f} | {s('dense'):.3f} | {s('gpu'):.3f} | {s('upload'):.3f} | {'yes' if all(x['tokens']==rows['linear'][0]['tokens'] for x in v) else 'NO'} |")
    Path(f'fused-{stamp}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
SCENES=[('sky','Explain in two sentences why the sky is blue.',32,5500),
    ('rhine','The Rhine rises in the Swiss Alps, flows north through Lake Constance and reaches the North Sea in the Netherlands. '
     'In dry summers its level can fall so low that loaded barges cannot pass. Question: Why can barges not pass in dry summers? Answer:',12,1<<30)]
def validate(stamp,budget):
    """Other prompts, a longer answer and a longer prompt. Downloads at most budget experts in total and keeps only the packed form."""
    import shutil,statistics
    from packing import QDIR
    count=lambda:(QDIR/'experts.idx').stat().st_size//4
    start=count()
    free=shutil.disk_usage(QDIR).free
    print('experts on disk',start,'free GB',round(free/1e9,1),'download budget',budget,flush=True)
    if free<budget*1671168+12e9:raise SystemExit('not enough free disk space for the budget')
    result={}
    def note():Path(f'validate-{stamp}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    def step(scene,label,fn):
        print(time.strftime('%H:%M:%S'),scene,label,flush=True)
        try:r=fn()
        except Exception as e:r=dict(error=str(e))
        result[scene].setdefault(label,[]).append(r)
        note()
        return r
    fused=['--cap','0','--dense','fused','--warm']
    keep={'RLP_KEEP_RAW':'0'}
    for name,prompt,tokens,share in SCENES:
        result[name]=dict(prompt=prompt)
        left=budget-(count()-start)
        before=count()
        t=time.time()
        step(name,'fetch',lambda:one(stamp,name,prompt,True,'batch-fetch',tokens,fused,{**keep,'RLP_MAX_FETCH':str(max(0,min(left,share)))}))
        result[name]['fetched']=count()-before
        result[name]['fetch_seconds']=time.time()-t
        note()
        if 'error' in result[name]['fetch'][0]:continue
        off={'RLP_MAX_FETCH':'0'}
        for i in (1,2):step(name,'fused',lambda:one(stamp,name,prompt,True,f'batch-fused{i}',tokens,fused,off))
        step(name,'fused-seq-prefill',lambda:one(stamp,name,prompt,True,'seq-fused',tokens,fused,off))
        step(name,'fused-prefetch10',lambda:one(stamp,name,prompt,True,'batch-ahead10',tokens,fused+['--prefetch','10'],off))
        # Full-precision shared layers take slightly different routes, so the reference may fetch a few experts of its own.
        left=budget-(count()-start)
        step(name,'reference-fetch',lambda:one(stamp,name,prompt,True,'batch-ref0',tokens,['--cap','0','--warm'],{**keep,'RLP_MAX_FETCH':str(max(0,min(left,800)))}))
        step(name,'reference',lambda:one(stamp,name,prompt,True,'batch-ref1',tokens,['--cap','0','--warm'],off))
        for mode in ('enter','typing','enter','typing'):
            def typed(mode=mode):
                tag=f'typed-{stamp}-{name}-{mode}-{len(result[name].get("typed-"+mode,[]))}'
                with open(tag+'.log','w',encoding='utf-8') as log:
                    code=subprocess.call([sys.executable,'-B','typed.py','--tag',tag,'--tokens','4','--dense','fused','--mode',mode,'--prompt',prompt],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'RLP_MAX_FETCH':'0'})
                if code:raise RuntimeError(f'{tag} failed')
                return load(tag)
            step(name,'typed-'+mode,typed)
    result['total_fetched']=count()-start
    note()
    print('done, fetched',result['total_fetched'],flush=True)
def extended(stamp):
    """Everything offline on the full expert pack: unseen prompts, a long prompt, a long answer, Chinese and Japanese, typing."""
    fused=['--cap','0','--dense','fused','--warm']
    off={'RLP_MAX_FETCH':'0'}
    result={}
    def note():Path(f'extended-{stamp}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    only=[s for s in os.environ.get('RLP_EXTENDED_ONLY','').split(',') if s]
    def step(label,fn):
        if only and label not in only:return
        print(time.strftime('%H:%M:%S'),label,flush=True)
        try:r=fn()
        except Exception as e:r=dict(error=str(e))
        result.setdefault(label,[]).append(r)
        note()
    def typed(name,prompt,mode):
        tag=f'typed-{stamp}-{name}-{mode}-{len(result.get(f"{name} typed-{mode}",[]))}'
        with open(tag+'.log','w',encoding='utf-8') as log:
            text=Path(tag+'.prompt.txt')
            text.write_text(prompt,encoding='utf-8')
            code=subprocess.call([sys.executable,'-B','typed.py','--tag',tag,'--tokens','4','--mode',mode,'--prompt',prompt],stdout=log,stderr=subprocess.STDOUT,env={**os.environ,**off})
        if code:raise RuntimeError(f'{tag} failed')
        return load(tag)
    paper='List three everyday uses of a paperclip.'
    water='What is the boiling point of water at sea level, and why does it change on a mountain?'
    zh='用两句话解释为什么天空是蓝色的。'
    ja='日本の首都はどこですか。理由も一文で説明してください。'
    for i in (1,2):step('paperclip',lambda:one(stamp,'paperclip',paper,True,f'batch-{i}',24,fused,off))
    step('water',lambda:one(stamp,'water',water,True,'batch-1',24,fused,off))
    step('paperclip no warm',lambda:one(stamp,'paperclip',paper,True,'batch-cold',24,fused[:-1],off))
    step('chinese',lambda:one(stamp,'zh',zh,True,'batch-1',24,fused,off))
    step('chinese reference',lambda:one(stamp,'zh',zh,True,'batch-ref',24,['--cap','0','--warm'],off))
    step('japanese',lambda:one(stamp,'ja',ja,True,'batch-1',24,fused,off))
    step('long answer',lambda:one(stamp,'sky',SCENES[0][1],True,'batch-128',128,fused,off))
    step('long answer prefetch10',lambda:one(stamp,'sky',SCENES[0][1],True,'batch-128-ahead',128,fused+['--prefetch','10'],off))
    step('long prompt',lambda:one(stamp,'long',LONG,True,'batch-1',24,fused,off))
    step('long prompt',lambda:one(stamp,'long',LONG,True,'batch-2',24,fused,off))
    step('long prompt seq prefill',lambda:one(stamp,'long',LONG,True,'seq-1',24,fused,off))
    for mode in ('enter','typing','enter','typing'):step(f'water typed-{mode}',lambda:typed('water',water,mode))
    step('long typed-typing',lambda:typed('long',LONG,'typing'))
    print('done',flush=True)
def typing(stamp,tokens):
    """First token after Enter: whole prompt at Enter, the same with the expert pack in RAM, and prefill while typing."""
    import statistics
    rows={}
    for i in (1,2,3):
        for name,extra in (('enter-disk',['--mode','enter','--no-warm']),('enter',['--mode','enter']),('typing',['--mode','typing'])):
            tag=f'typed-{stamp}-{name}-{i}'
            print('running',tag,flush=True)
            with open(tag+'.log','w',encoding='utf-8') as log:
                code=subprocess.call([sys.executable,'-B','typed.py','--tag',tag,'--tokens',str(tokens)]+extra,stdout=log,stderr=subprocess.STDOUT)
            if code:raise RuntimeError(f'{tag} failed, see {tag}.log')
            rows.setdefault(name,[]).append(load(tag))
    lines=['| Mode | Prompt tokens run before Enter | First token after Enter (s), three runs | Median | Decode tokens/s | Startup: weights + pack into RAM (s) | Same tokens |','|---|---:|---|---:|---:|---:|---|']
    base=rows['enter-disk'][0]['tokens']
    for name,v in rows.items():
        t=[r['first_token_after_enter'] for r in v]
        lines.append(f"| {name} | {v[0]['fed_before_enter']} of {v[0]['prompt_tokens']} | {', '.join(f'{x:.2f}' for x in t)} | {statistics.median(t):.2f} | "
            f"{statistics.median(r['decode_tps'] for r in v):.2f} | {statistics.median(r['load_seconds']+r.get('warm_seconds',0) for r in v):.1f} | {'yes' if all(r['tokens']==base for r in v) else 'NO'} |")
    Path(f'typed-{stamp}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--long',action='store_true')
    ap.add_argument('--base',action='store_true',help='default prompt only, offline, no downloads')
    ap.add_argument('--tokens',type=int,default=12)
    ap.add_argument('--prefetch',action='store_true',help='compare numbers of prefetch guesses per layer')
    ap.add_argument('--extended',action='store_true',help='offline checks on the full expert pack: unseen, long, Chinese, Japanese, typing')
    ap.add_argument('--validate',action='store_true',help='other prompts, a longer answer and a longer prompt; downloads experts')
    ap.add_argument('--budget',type=int,default=9800,help='most experts --validate may download, 6 MiB each')
    ap.add_argument('--fused',action='store_true',help='recurrence on the CPU against on the GPU')
    ap.add_argument('--typing',action='store_true',help='first token after Enter with and without prefill while typing')
    ap.add_argument('--sweep',action='store_true',help='compare GPU memory splits instead of prefill modes')
    args=ap.parse_args()
    stamp=time.strftime('%Y%m%d-%H%M%S')
    if args.extended:
        extended(stamp)
        raise SystemExit
    if args.validate:
        validate(stamp,args.budget)
        raise SystemExit
    if args.fused:
        fused(stamp,args.tokens)
        raise SystemExit
    if args.prefetch:
        ahead(stamp,args.tokens)
        raise SystemExit
    if args.typing:
        typing(stamp,args.tokens)
        raise SystemExit
    if args.sweep:
        sweep(stamp,args.tokens)
        raise SystemExit
    rows=[]
    def save():
        Path(f'bench-{stamp}.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),encoding='utf-8')
        lines=['| Prompt | Tokens in | Prefill | Load (s) | First token (s) | read | upload | gpu | cpu | Decode tokens/s | GPU hits | MB/token | Same output |','|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for r in rows:
            s=r['prefill_stages']
            ref=next(x for x in rows if x['prompt']==r['prompt'])
            lines.append(f"| {r['prompt']} | {r['prompt_tokens']} | {r['mode']} | {r['load']:.2f} | {r['ttft']:.2f} | {s['read']:.2f} | {s['upload']:.2f} | {s['gpu']:.2f} | {s['cpu']+s['head']:.2f} | {r['decode_tps']:.3f} | {r['gpu_hit_pct']:.2f}% | {r['upload_MB_per_token']:.1f} | {'yes' if r['tokens']==ref['tokens'] else 'NO'} |")
        Path(f'bench-{stamp}.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        return lines
    plan=[(n,p,o,m) for n,p,o in PROMPTS[:1] for m in ('seq1','batch1','seq2','batch2')]
    # New prompts fetch their experts on the first pass. The two passes after it compare the prefill modes on a filled cache.
    if not args.base:plan+=[(n,p,True,m) for n,p,o in PROMPTS[1:]+([('long',LONG,True)] if args.long else []) for m in ('batch0','seq1','batch1')]
    for n,p,o,m in plan:
        print('running',n,m,flush=True)
        rows.append(one(stamp,n,p,o,m,args.tokens))
        print('\n'.join(save()[-1:]),flush=True)
    print('\n'.join(save()))
    bad=[r['tag'] for r in rows if r['tokens']!=next(x for x in rows if x['prompt']==r['prompt'])['tokens']]
    if bad:raise SystemExit('Output differs between prefill modes: '+', '.join(bad))
