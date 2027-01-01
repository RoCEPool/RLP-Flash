"""Prefill while the prompt is still being typed.

The model is causal, so the part of the prompt that will not change can run before Enter. When Enter arrives
only the held-back tail is left. An edit to earlier text rolls the state back to a saved snapshot.
"""
from next import *
class Session:
    def __init__(self,pool,tokenizer,keep=6):
        self.pool,self.tokenizer,self.keep=pool,tokenizer,keep
        self.reset()
    def reset(self):
        self.net=Next(self.pool)
        self.fed=[]
        self.snaps=[]
        self.hidden=None
        self.rollbacks=self.wasted=0
    def ids(self,text):return self.tokenizer.encode(text).ids
    def stable(self,text):
        """Token IDs unlikely to change as typing continues: whole words when there are spaces, otherwise all but the last two tokens."""
        cut=max(text.rfind(' '),text.rfind('\n'))
        if cut>=0 and len(text)-cut<=24:return self.ids(text[:cut])
        return self.ids(text)[:-2]
    def align(self,ids):
        n=0
        while n<min(len(ids),len(self.fed)) and ids[n]==self.fed[n]:n+=1
        if n<len(self.fed):self.rollback(n)
    def rollback(self,n):
        """Back to the newest snapshot at or before token n. Tokens after it are fed again."""
        while self.snaps and self.snaps[-1][0]>n:self.snaps.pop()
        self.rollbacks+=1
        if self.snaps:
            snap=self.snaps.pop()
            self.net.restore(snap)
            kept=snap[0]
        else:
            kept=0
            self.net=Next(self.pool)
        self.wasted+=len(self.fed)-kept
        self.fed=self.fed[:kept]
        self.hidden=None
    def push(self,ids):
        self.snaps.append(self.net.snapshot())
        del self.snaps[:-self.keep]
        self.hidden=self.net.forward(get('model.embed_tokens.weight')[ids])[-1]
        self.fed+=ids
    def advance(self,text,budget=16):
        """Call while the user types. Feeds at most budget tokens and returns how many."""
        ids=self.stable(text)
        self.align(ids)
        new=ids[len(self.fed):len(self.fed)+budget]
        if new:self.push(new)
        return len(new)
    def finish(self,text):
        """Enter was pressed. Returns the logits for the first generated token."""
        ids=self.ids(text)
        if not ids:raise ValueError('empty prompt')
        self.align(ids)
        if len(self.fed)>=len(ids):self.rollback(len(ids)-1)
        self.push(ids[len(self.fed):])
        return self.net.logits(self.hidden)
    def generate(self,logits,n,stop=(151643,151645)):
        """Greedy decode after finish. Yields token IDs."""
        for i in range(n):
            token=int(logits.argmax())
            yield token
            if token in stop or i==n-1:return
            self.hidden=self.net.forward(get('model.embed_tokens.weight')[[token]])[-1]
            logits=self.net.logits(self.hidden)
