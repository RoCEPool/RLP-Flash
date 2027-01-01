"""Interactive RLP-Flash. The prompt is prefilled while you type; Enter only has the last word left to run.

python chat.py                     speed profile: linear-attention projections on the GPU, INT4
python chat.py --dense none        0.6 numerics
Ctrl+C or an empty line quits.
"""
import argparse,queue,sys,threading
import run
from run import *
from session import Session
def start(dense='linear',bits=4,cap=0,online=False,warm=True):
    """Everything that can happen before a prompt exists: GPU pool, shared weights, expert pack in RAM."""
    if not online:os.environ['RLP_OFFLINE']='1'
    run.STORE=Store(QDIR,PACKED)
    threads=ThreadPoolExecutor(10)
    pool=Pool(threads,cap,100,dense,bits)
    from next import preload
    info=dict(slots=pool.capacity,dense=dense,dense_bits=bits,load_seconds=preload(threads,pool.dense.at if pool.dense else ()))
    if warm:info['warm_experts'],info['warm_seconds']=pool.warm()
    return pool,Tokenizer.from_file('tokenizer.json'),info
def keyboard(q):
    import msvcrt
    while True:
        ch=msvcrt.getwch()
        if ch in '\x00\xe0':msvcrt.getwch()
        else:q.put(ch)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dense',choices=list(LEVELS),default='linear')
    ap.add_argument('--dense-bits',type=int,choices=[4,8],default=4)
    ap.add_argument('--cap',type=int,default=0)
    ap.add_argument('--online',action='store_true',help='download experts that are not cached yet')
    ap.add_argument('--tokens',type=int,default=64)
    a=ap.parse_args()
    pool,tok,info=start(a.dense,a.dense_bits,a.cap,a.online)
    print('ready',info,flush=True)
    s=Session(pool,tok)
    q=queue.Queue()
    threading.Thread(target=keyboard,args=(q,),daemon=True).start()
    write=lambda t:(sys.stdout.write(t),sys.stdout.flush())
    try:
        while True:
            write('\n> ')
            s.reset()
            text,entered=[],None
            while entered is None:
                try:chars=[q.get(timeout=.02)]
                except queue.Empty:chars=[]
                while not q.empty():chars.append(q.get())
                for ch in chars:
                    if ch=='\r':entered=time.perf_counter()
                    elif ch in '\x03\x1a':raise KeyboardInterrupt
                    elif ch=='\b':
                        if text:
                            text.pop()
                            write('\b \b')
                    else:
                        text.append(ch)
                        write(ch)
                # Nothing new was typed in the last moment: use the time to run the stable part of the prompt.
                if entered is None and not chars and text:s.advance(''.join(text))
            prompt=''.join(text)
            if not prompt.strip():break
            ahead=len(s.fed)
            logits=s.finish(prompt)
            first=time.perf_counter()-entered
            write('\n')
            out,shown=[],''
            for token in s.generate(logits,a.tokens):
                out.append(token)
                now=tok.decode(out)
                write(now[len(shown):])
                shown=now
            total=time.perf_counter()-entered
            print(f'\n[{ahead} of {len(s.fed)-len(out)+1} prompt tokens ran while typing | first token {first:.2f} s after Enter | '
                  f'{(len(out)-1)/max(total-first,1e-9):.2f} tokens/s | rollbacks {s.rollbacks}]',flush=True)
    except KeyboardInterrupt:pass
    finally:
        pool.threads.shutdown(wait=False,cancel_futures=True)
        pool.close()
