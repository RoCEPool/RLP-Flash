import ctypes as c,os
from pathlib import Path
import numpy as np
P,I,S,R=c.c_void_p,c.c_int,c.c_size_t,c.byref
def checked(lib,name,*args):
    code=getattr(lib,name)(*args)
    if code: raise RuntimeError(name,code)

def compile_kernel():
    from importlib.metadata import distribution
    folder=Path(distribution('nvidia-cuda-nvrtc-cu12').locate_file('nvidia/cuda_nvrtc/bin')).resolve()
    with os.add_dll_directory(str(folder)):
        lib=c.WinDLL(str(folder/'nvrtc64_120_0.dll'))
        builtins=c.WinDLL(str(folder/'nvrtc-builtins64_126.dll'))
        prog=P()
        code=Path(__file__).with_name('q4.cu').read_bytes()
        checked(lib,'nvrtcCreateProgram',R(prog),code,b'q4.cu',0,None,None)
        opts=(c.c_char_p*1)(b'--gpu-architecture=compute_75')
        n=S()
        if lib.nvrtcCompileProgram(prog,1,opts):
            lib.nvrtcGetProgramLogSize(prog,R(n))
            buf=c.create_string_buffer(n.value)
            lib.nvrtcGetProgramLog(prog,buf)
            raise RuntimeError(buf.value)
        checked(lib,'nvrtcGetPTXSize',prog,R(n))
        buf=c.create_string_buffer(n.value)
        checked(lib,'nvrtcGetPTX',prog,buf)
        checked(lib,'nvrtcDestroyProgram',R(prog))
        return buf

class GPU:
    def __init__(self):
        self.lib=c.WinDLL('nvcuda.dll')
        self.call('cuInit',0)
        self.ctx=P()
        self.call('cuCtxCreate_v2',R(self.ctx),0,0)
        name=c.create_string_buffer(256)
        self.call('cuDeviceGetName',name,256,0)
        self.name=name.value.decode()
        mod=P()
        self.fn=P()
        self.call('cuModuleLoadData',R(mod),compile_kernel())
        self.call('cuModuleGetFunction',R(self.fn),mod,b'pack4')
        self.prefill=P()
        self.call('cuModuleGetFunction',R(self.prefill),mod,b'experts')
        self.dense4,self.dense8=P(),P()
        self.call('cuModuleGetFunction',R(self.dense4),mod,b'dense4')
        self.call('cuModuleGetFunction',R(self.dense8),mod,b'dense8')
        self.small,self.conv,self.state=P(),P(),P()
        for f,name in ((self.small,b'small'),(self.conv,b'conv'),(self.state,b'state')):self.call('cuModuleGetFunction',R(f),mod,name)
        self.mod=mod
        # Tokens per kernel launch. 64 keeps one launch far below the Windows display-driver watchdog on a laptop GPU.
        self.batch=64
        self.allocated=0
        self.x=self.alloc(16<<20)
        self.y=self.alloc(16<<20)
        self.copy=P()
        self.call('cuStreamCreate',R(self.copy),1)
    def call(self,name,*args): checked(self.lib,name,*args)
    def free(self):
        a,b=S(),S()
        self.call('cuMemGetInfo_v2',R(a),R(b))
        return a.value
    def alloc(self,n):
        d=P()
        self.call('cuMemAlloc_v2',R(d),S(n))
        self.allocated+=n
        return d.value
    def pin(self,n):
        h=P()
        self.call('cuMemHostAlloc',R(h),S(n+4096),0)
        return h.value,(h.value+4095)&~4095
    def event(self):
        e=P()
        self.call('cuEventCreate',R(e),2)
        return e
    def send(self,h,d,n,e):
        self.call('cuMemcpyHtoDAsync_v2',P(d),P(h),S(n),self.copy)
        self.call('cuEventRecord',e,self.copy)
    def wait(self,e):self.call('cuEventSynchronize',e)


