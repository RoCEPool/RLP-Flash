"""Append-only pack of INT4 experts. One file, fixed-size records, one open handle per reader thread."""
import os,shutil,threading
import numpy as np
class Store:
    def __init__(self,folder,size,reserve=9_000_000_000):
        folder.mkdir(parents=True,exist_ok=True)
        self.folder,self.size,self.reserve=folder,size,reserve
        self.pack=folder/'experts.pack'
        self.index=folder/'experts.idx'
        self.lock=threading.Lock()
        self.local=threading.local()
        for f in (self.pack,self.index):
            if not f.exists():f.write_bytes(b'')
        keys=np.fromfile(self.index,np.int32)
        n=min(len(keys),self.pack.stat().st_size//size)
        # A crash between the two appends leaves a partial tail. Drop it.
        os.truncate(self.pack,n*size)
        os.truncate(self.index,n*4)
        self.pos={int(k):i for i,k in enumerate(keys[:n])}
        self.data=open(self.pack,'ab')
        self.keys=open(self.index,'ab')
        self.ingested=self.ingest()
    def ingest(self):
        """Adopt experts saved one file each by 0.6. The old files are left in place."""
        n=0
        for e in os.scandir(self.folder):
            if e.name.isdigit() and int(e.name) not in self.pos and e.stat().st_size==self.size:
                with open(e.path,'rb') as f:self.add(int(e.name),f.read())
                n+=1
        return n
    def __contains__(self,k):return k in self.pos
    def __len__(self):return len(self.pos)
    def read(self,k):
        i=self.pos.get(k)
        if i is None:return None
        f=getattr(self.local,'f',None)
        if f is None:f=self.local.f=open(self.pack,'rb',buffering=0)
        f.seek(i*self.size)
        b=f.read(self.size)
        if len(b)!=self.size:raise IOError(('short expert read',k,len(b)))
        return b
    def add(self,k,b):
        assert len(b)==self.size
        with self.lock:
            if k in self.pos:return
            if shutil.disk_usage(self.folder).free<len(b)+self.reserve:raise IOError('Cache drive reserve')
            self.data.write(b)
            self.data.flush()
            self.keys.write(np.int32(k).tobytes())
            self.keys.flush()
            self.pos[k]=len(self.pos)
    def close(self):
        self.data.close()
        self.keys.close()
