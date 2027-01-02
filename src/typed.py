"""Replay a prompt as if it were typed, and time the first token after Enter.

--mode typing   prefill the stable part of the prompt while characters arrive
--mode enter    wait for Enter, then run the whole prompt (same process state otherwise)
Startup (weights, GPU pool, expert pack into RAM) finishes before the first character in both modes.
"""
import argparse,json,time
from pathlib import Path
from chat import start
from session import Session
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--tag',required=True)
    ap.add_argument('--mode',choices=['typing','enter'],default='typing')
    ap.add_argument('--prompt',default='The capital of France is')
    ap.add_argument('--cps',type=float,default=5,help='typing speed in characters per second')
    ap.add_argument('--tokens',type=int,default=12)
    ap.add_argument('--dense',default='fused')
    ap.add_argument('--dense-bits',type=int,default=4)
    ap.add_argument('--no-warm',action='store_true')
    ap.add_argument('--online',action='store_true')
    a=ap.parse_args()
    pool,tok,info=start(a.dense,a.dense_bits,0,a.online,not a.no_warm,wait=True)
    try:
        s=Session(pool,tok)
        before=pool.seconds.copy()
        begin=time.perf_counter()
        enter=begin+len(a.prompt)/a.cps
        while time.perf_counter()<enter:
            typed=a.prompt[:int((time.perf_counter()-begin)*a.cps)]
            if a.mode=='enter' or not s.advance(typed):time.sleep(.01)
        ahead=len(s.fed)
        logits=s.finish(a.prompt)
        first=time.perf_counter()-enter
        tokens=list(s.generate(logits,a.tokens))
        total=time.perf_counter()-enter
        stages={k:pool.seconds[k]-before[k] for k in ('read','pack','upload','gpu')}
        info.update(tag=a.tag,mode=a.mode,prompt=a.prompt,cps=a.cps,typing_seconds=len(a.prompt)/a.cps,prompt_tokens=len(s.ids(a.prompt)),
            fed_before_enter=ahead,first_token_after_enter=first,decode_tps=(len(tokens)-1)/(total-first),tokens=tokens,text=tok.decode(tokens),
            rollbacks=s.rollbacks,wasted_tokens=s.wasted,stages=stages,requests=dict(pool.stats))
        Path(a.tag+'.json').write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(info,ensure_ascii=False),flush=True)
    finally:
        pool.threads.shutdown(wait=False,cancel_futures=True)
        pool.close()
