from local import *
from metrics import metrics
import sys
if __name__=='__main__':
    tag=sys.argv[1]
    if Path(tag+'.json').exists():raise FileExistsError(tag)
    cold=json.loads(Path('cold.json').read_text())
    tok=Tokenizer.from_file('tokenizer.json')
    with ThreadPoolExecutor(6) as th:
        p=Retained(th,12)
        try:
            r=Next(p).generate(cold['prompt'],len(cold['tokens']),tag,tok)
            verify(r,tag,cold)
            print(metrics(tag))
        finally:p.close()
