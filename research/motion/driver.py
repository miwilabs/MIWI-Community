"""MIWI Community GPU execution plan. stdlib driver bridge. All training math runs as Z3R0 PTX."""
import ctypes as C,os,math,time,struct,hashlib,json,sys,subprocess
from pathlib import Path
H=C.c_uint64; P=C.c_void_p; R=C.byref
cu=C.WinDLL('nvcuda.dll') if os.name=='nt' else C.CDLL('libcuda.so.1')
def cuop(op,*args):
 e=getattr(cu,'cu'+op)(*args)
 if e: raise RuntimeError(op,e)
def initialize(path):
 global root,device,mod,ctx
 root=Path(path)
 cuop('Init',0)
 ctx=P();mod=P()
 name=C.create_string_buffer(128)
 cuop('DeviceGetName',name,128,0)
 device=name.value.decode()
 cuop('DevicePrimaryCtxRetain',R(ctx),0);cuop('CtxSetCurrent',ctx)
 logs=C.create_string_buffer(8000)
 options=(C.c_int*2)(5,6); vals=(P*2)(C.addressof(logs),8000)
 try:cuop('ModuleLoadDataEx',R(mod),(root/'Genesis.ptx').read_bytes(),2,options,vals)
 except Exception:print(logs.value[:1300]);raise
 print('GPU',device,flush=True)
def allocate(n):
 p=H();cuop('MemAlloc_v2',R(p),H(n))
 return p.value
def download(ptr,n):
 out=C.create_string_buffer(n);cuop('MemcpyDtoH_v2',out,H(ptr),H(n));return out.raw
def upload(ptr,b):cuop('MemcpyHtoD_v2',H(ptr),b,H(len(b)))
def zero(ptr,n):cuop('MemsetD8_v2',H(ptr),0,H(n))
def sync():cuop('CtxSynchronize')
funcs={}
def grid(name,blocks,*args):
 if name not in funcs:
  f=P();cuop('ModuleGetFunction',R(f),mod,name.encode());funcs[name]=f
 argsbuf=(H*len(args))(*args)
 av=(P*len(args))(*(C.addressof(argsbuf)+i*8 for i in range(len(args))))
 cuop('LaunchKernel',funcs[name],blocks,1,1,256,1,1,0,None,av,None)
def run(name,n,*args):grid(name,(n+255)//256,*args,n)
