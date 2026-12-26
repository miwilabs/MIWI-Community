import learn as l
from pathlib import Path
import subprocess,sys,os,json
here=Path(__file__).resolve().parent
seed=int(sys.argv[1]) if len(sys.argv)>1 else 42
start=int(sys.argv[2]) if len(sys.argv)>2 else 12
assert seed in (42,137,256) and 1<=start<=21
W,H=1280,720;n=W*H
l.init(n);l.upload(l.weights,(here/f'../Results/T4-{seed}.miwi').read_bytes())
src=open(here/'../Visual/koi.rgb','rb')
def frame(k):
 src.seek(3*n*k);return src.read(3*n)
def mid(*frames):
 l.context(b''.join(frames),W,H,n)
 return l.predict(n)
def half(i):
 unpack.stdin.write(mid(*[frame(i+k) for k in [-1,0,1,2]]))
 x=unpack.stdout.read(3*n);assert len(x)==3*n;return x
with subprocess.Popen(['node',str(here/'unpack.cjs')],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as unpack, subprocess.Popen(['node',str(here/'mux.cjs'),str(W),str(H)],stdin=subprocess.PIPE) as mux:
 prev=half(start-1) if start>1 else frame(start-1)
 center=half(start)
 for k in range(start,start+72):
  a,b=frame(k),frame(k+1)
  after=half(k+1)
  for f,inter in [(a,None),(None,(prev,a,center,b)),(center,None),(None,(a,center,b,after))]:
   if inter:packed=mid(*inter)
   else:
    l.upload(l.raw,f);l.run('still',n,l.raw,l.pixels);packed=l.download(l.pixels,n*4)
   mux.stdin.write(packed)
  prev,center=center,after
 mux.stdin.close();unpack.stdin.close()
 assert mux.wait()==0 and unpack.wait()==0
Path('motion-cut.json').write_text(json.dumps(dict(seed=seed,start=start,original=72,generated=216)))

