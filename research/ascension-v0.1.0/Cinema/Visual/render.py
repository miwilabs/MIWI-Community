from driver import *
from math import sin,cos
import zlib
def pack(data):return struct.pack('<%df'%len(data),*data)
def preview(idx,raw):
 def chunk(tag,d):return struct.pack('>I',len(d))+tag+d+struct.pack('>I',zlib.crc32(tag+d))
 Path(f'{tag}-{idx}.png').write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(b''.join(b'\0'+raw[i:i+w*3] for i in range(0,len(raw),w*3))))+chunk(b'IEND',b''))
def camera(t):
 if t<3:return (t,t*1.28,-.09+.036*t,.72,.96+t*.022,0)
 if t<6:return (t,t*1.4,-.11+.013*(t-3),.93,1.62,1)
 if t<10:return (t,12-1.81*t,.22-.093*(t-6),.862,1.17,2)
 return (t,-5+t*.5,-.098+.017*(t-10),.68,.98,3)
w=int(sys.argv[1]);h=w*9//16;n=w*h;tag=sys.argv[2]
frames=list(map(int,sys.argv[3:])) or list(range(288))
import random
initialize(Path('.'));rng=random.Random(42)
ctrl,noise,back,front,dst=[allocate(b) for b in (32,65536*4,n*12,n*4,n*4)]
upload(noise,pack([rng.random() for i in range(65536)]))
cel=subprocess.Popen(['node','draw.cjs',str(w),str(1 if tag=='pilot' else 2),*map(str,frames)],stdout=subprocess.PIPE)
rawfile=open(tag+'.rgb','wb')
for i in frames:
 upload(ctrl,pack(camera(i/24)))
 run('landscape',n,ctrl,noise,back,w,h)
 lay=cel.stdout.read(n*4)
 assert len(lay)==n*4;upload(front,lay)
 run('composite',n,ctrl,back,front,dst,w,h)
 f=download(dst,n*4)
 rgb=bytearray(3*n)
 import array
 d=array.array('f',f)
 if len(frames)<20:
  out=b''.join(int(x).to_bytes(3,'big') for x in d)
  preview(i,out)
 else:rawfile.write(f)
assert cel.wait()==0
rawfile.close()
