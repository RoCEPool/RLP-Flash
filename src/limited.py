from local import *
from metrics import metrics
if __name__=='__main__':
    cold=json.loads(Path('cold.json').read_text())
    tok=Tokenizer.from_file('tokenizer.json')
    with ThreadPoolExecutor(6) as threads:
        for ram in (12,):
            tag='ram'+str(ram)
            pool=Retained(threads,ram)
            try:
                r=Next(pool).generate(cold['prompt'],len(cold['tokens']),tag,tok)
                verify(r,tag,cold)
                print(metrics(tag),flush=True)
                Path(tag+'-checks.json').write_text(json.dumps(dict(cpu_relative_errors=pool.errors,exact_token_and_route_match=True,host_experts=len(pool.host),allocated_gpu=pool.g.allocated)))
            finally:pool.close()
