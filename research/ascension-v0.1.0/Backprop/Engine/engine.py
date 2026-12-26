"""MIWI GPU execution plan. stdlib driver bridge. All training math runs as Z3R0 PTX."""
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
def dims(batch,path):
 global B,T,W,G,N,tmp,off,base,gr,scratch,capacity,host,params,checkpoint
 B=batch;T=batch*48
 checkpoint=Path(path)
 with checkpoint.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='f5f50aede96f71b0a4018c2e617759d329f119aaf2f4bd464de4c02bdc3d75fc'
 params={};N=0
 for row in (root/'genesis.slots').read_text().splitlines():
  k,pos,n=row.split();n=int(n)//2;params[k]=(N,int(pos),n);N+=n
 assert N==404348672
 base=allocate(N*4);gr=allocate(N*4)
 tmp=allocate(8192*1024)
 W={k:base+pos*4 for k,(pos,_,_) in params.items()}
 G={k:gr+pos*4 for k,(pos,_,_) in params.items()}
 capacity=T*1024*1800*4
 scratch=allocate(capacity)
 host=allocate(8192)
 print('memory',2*N*4+capacity+8192*1024+8192,'batch',batch,flush=True)
def reset():
 with checkpoint.open('rb') as file:
  for k,(i,pos,n) in params.items():
   file.seek(pos);upload(tmp,file.read(2*n));run('unpack',n,tmp,W[k])
 sync()
def alloc(n):
 global off
 addr=scratch+off;off+=4*n
 if off>capacity:raise BufferError(off,capacity)
 return addr
def execute(records,train):
 global off
 assert len(records)==49*B
 tokens=b''.join(records[i:i+48] for i in range(0,len(records),49))
 upload(host,tokens)
 off=0;rev=[]
 def pair(n):
  a=alloc(n);g=alloc(n) if train else 0
  return (a,g)
 def back(op,*args):
  if train:rev.append((op,args))
 def kernel(name,n,*args):
  run(name,n,*args,0);back(run,name,n,*args,1)
 def mat(x,k,d,m):
  z=pair(T*m);w=W[k];dw=G[k]
  grid('gemm',((m+15)//16)*(T//16),x[0],w,z[0],T,m,d,0)
  back(grid,'gemm',(T//16)*((d+15)//16),z[1],w,x[1],T,d,m,1)
  back(grid,'gemm',((m+15)//16)*((d+15)//16),z[1],x[0],dw,m,d,T,2)
  return z
 D=1024;L=T*D
 def norm(x,k):
  z=pair(L);kernel('rms',T,x[0],W[k],z[0],x[1],G[k],z[1],D);return z
 def conv(x,k,d):
  z=pair(T*d);kernel('conv',T*d,x[0],W[k],z[0],x[1],G[k],z[1],d);return z
 def gate(x,y,n):
  z=pair(n);kernel('gate',n,x[0],y[0],z[0],x[1],y[1],z[1]);return z
 def plus(x,y):
  z=pair(L)
  for u in (x,y):
   run('plus',L,u[0],z[0]);back(run,'plus',L,z[1],u[1])
  return z
 def unit(x):
  z=pair(L*2);kernel('unit',T*32,x[0],z[0],x[1],z[1]);return z
 emb='byte_emb.weight';x=pair(L)
 zero(scratch,capacity)
 if train:zero(gr,N*4)
 run('lookup',L,host,W[emb],x[0],0);back(run,'lookup',L,host,G[emb],x[1],1)
 x=plus(x,conv(x,'stem_conv.weight',D))
 for l in range(24):
  key=lambda k:f'layers.{l}.{k}.weight'
  h=norm(x,key('norm1'))
  def proj(k,m=D):return mat(h,key(k),D,m)
  q=unit(conv(proj('q_proj',2*D),key('q_conv'),2*D))
  k=unit(conv(proj('k_proj',2*D),key('k_conv'),2*D))
  v=proj('v_proj');u=pair(L)
  kernel('vscale',T*16,q[0],k[0],v[0],u[0],q[1],k[1],v[1],u[1])
  d=proj('decay_proj',32);bias=f'layers.{l}.decay_proj.bias'
  p=pair(T*32);kernel('phase',B*16,d[0],W[bias],p[0],d[1],G[bias],p[1])
  a=pair(L);grid('hadamard',T,h[0],a[0]);back(grid,'hadamard',T,a[1],h[1])
  r=mat(a,key('bank_router'),D,8);b=pair(T*8)
  kernel('route',T,r[0],b[0],r[1],b[1])
  y=pair(L);coeff=alloc(T*768)
  kernel('pairs',T*768,q[0],k[0],u[0],p[0],b[0],coeff,q[1],k[1],u[1],p[1],b[1],y[1])
  run('applymat',L,u[0],coeff,y[0])
  x=plus(x,mat(gate(proj('out_gate'),y,L),key('out_proj'),D,D))
  f=norm(x,key('norm2'))
  x=plus(x,mat(gate(mat(f,key('w_gate'),D,3072),mat(f,key('w_up'),D,3072),L*3),key('w_down'),3072,D))
 h=norm(x,'final_norm.weight')
 logits=alloc(B*10)
 run('head',B*10,h[0],W[emb],logits)
 scores=struct.unpack('<%df'%(10*B),download(logits,40*B))
 assert all(map(math.isfinite,scores))
 if train:
  upload(host+T,records[48::49])
  dz=alloc(B*10)
  run('lossgrad',B*10,logits,host+T,dz,B)
  run('headgrad',L,h[0],W[emb],dz,h[1],G[emb])
  for op,args in reversed(rev):op(*args)
  sync()
 return scores


