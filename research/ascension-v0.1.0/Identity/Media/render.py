from driver import *
from math import sin,cos,pi,exp,sqrt
timeline=Path('timeline.json')
if '--preview' in sys.argv and not timeline.exists():
 table={'names':['Fin','Ada','Roy'],'events':[[0,1,2],[1,2,1],[2,0,3],[0,2,1],[2,1,2],[1,0,1]]}
else:table=json.loads(timeline.read_bytes())
assert len(table['names'])==3 and len(table['events'])==6 and all(a!=b and 0<=a<=2 and 0<=b<=2 and 0<q<=3 for a,b,q in table['events'])
def stage(t):
 i=min(5,int(t/2));p=t-i*2;start,end,q=table['events'][i]
 colors=[(0.018,0.85,0.70),(1.0,0.245,0.028),(0.22,0.29,1.0)]
 location=[(-1.83,0.96+0.046*sin(t*2.1),0),(0,1.18+0.062*sin(t*1.93+1),-0.65),(1.83,0.97+0.054*sin(t*1.99+3),0)]
 def pulse(k):
  return sum(exp(-((t-(j*2+1.5))/.205)**2) if b==k else .5*exp(-((t-(j*2+.28))/.20)**2) if a==k else 0 for j,(a,b,v) in enumerate(table['events']))
 vals=[]
 for k,pos in enumerate(location):vals.extend([*pos,.591+.012*pulse(k),*colors[k],pulse(k)])
 src=location[start];dst=location[end]
 def path(k,u):
  s=sin(u*pi)
  return [src[0]*(1-u)+u*dst[0],src[1]*(1-u)+u*dst[1]+s*(1.03+.19*(k-(q-1)/2)),src[2]*(1-u)+u*dst[2]+s*(.32+.23*(k-(q-1)/2))]
 for j in range(17):
  for k in range(3):
   u=(p-.25-j*.023-k*.04)/(1.25-(q-1)*.04)
   if k>=q or not 0<u<1:vals.extend([0]*8);continue
   color=[(1-u)*c+u*d for c,d in zip(colors[start],colors[end])]
   vals.extend([*path(k,u),.072 if j==0 else .082*(1-j/19),*color,(1-j/17)**2*.59])
 return vals
def camera(t):
 a=-.48+.085*t;s=.13+.05*cos(1.4*t);r=8.9-.47*sin(t*.51);h=1.17;x=0
 if 4<=t<8:
  u=t-4;a=.35-.134*u;s=.27+.061*u;r=8.91-.16*u;h=1.1
 if t>=8:
  u=t-8;a=-.28+.145*u;s=.12+.024*u;r=8.1+.39*u;h=1.13
 return [t,t%2,a,s,r,h,x]
def pack(values):return struct.pack('<%df'%len(values),*values)
initialize(Path('.'))
w=int(sys.argv[1]);height=w*9//16;assert height*16==w*9
n=w*height
ctrl=allocate(64);scene=allocate(54*8*4);stageout=allocate(12*n);frame=allocate(4*n)
jitter=[(.185,.56),(.781,.398),(.36,.131),(.662,.87)]
def one(f):
 zero(stageout,n*12)
 for j,(jx,jy) in enumerate(jitter):
  timepoint=(f+.18+.16*j)/24
  upload(ctrl,pack([*camera(timepoint),jx,jy]));upload(scene,pack(stage(timepoint)))
  run('image',n,ctrl,scene,stageout,w,height)
 run('finish',n,stageout,frame,w,height,len(jitter))
 return download(frame,4*n)
if '--preview' in sys.argv:
 for idx in map(int,sys.argv[3:]):
  raw=one(idx);import zlib
  def chunk(tag,data):return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))
  rgb=b''.join(int(x).to_bytes(3,'big') for x, in struct.iter_unpack('<f',raw))
  Path('preview-%d.png'%idx).write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,height,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(b''.join(b'\0'+rgb[i:i+w*3] for i in range(0,len(rgb),w*3))))+chunk(b'IEND',b''))
else:
 dest=subprocess.Popen(['node','mux.cjs',str(w),str(height)],stdin=subprocess.PIPE)
 start=time.perf_counter()
 for idx in range(288):
  dest.stdin.write(one(idx))
  if idx%24==0:print('frame',idx,'elapsed',time.perf_counter()-start,flush=True)
 dest.stdin.close();assert dest.wait()==0
