from driver import *
import random,statistics,base64
WIDTH=32;HEIGHT=24
def init(cap):
 global raw,feat,labels,work,weights,grad,m,v,pixels
 initialize(Path(__file__).resolve().parent)
 raw=allocate(12*cap);feat=allocate(64*cap);labels=allocate(3*cap);work=allocate(64*cap);pixels=allocate(4*cap)
 weights,grad,m,v=[allocate(160*4) for _ in range(4)]
def context(q,width,height,n):
 assert len(q)==12*n and n%(width*height)==0
 upload(raw,q)
 run('trace',n,raw,feat,width,height)
def prep(group):
 n=len(group)*WIDTH*HEIGHT
 context(b''.join(x for x,y in group),WIDTH,HEIGHT,n)
 upload(labels,b''.join(y for x,y in group))
 return n
def predict(n):
 run('mix',n,feat,weights,labels,grad,work,0)
 run('pack',n,work,pixels)
 return download(pixels,n*4)
def error(group):
 n=prep(group);pred=predict(n)
 a=b''.join(y for x,y in group)
 w=WIDTH*HEIGHT*3
 l=b''.join(x[w:2*w] for x,y in group);r=b''.join(x[2*w:3*w] for x,y in group)
 rgb=b''.join(int(f).to_bytes(3,'big') for f, in struct.iter_unpack('<f',pred))
 return [round(math.sqrt(sum((o-t)**2 for o,t in zip(s,a))/len(a)),5) for s in [l,[(x+y)*0.5 for x,y in zip(l,r)],rgb]]
def learn():
 blob=Path('clips.bin').read_bytes();w=WIDTH*HEIGHT*3;unit=w*5
 assert len(blob)==48*unit
 seq=[(blob[i:i+4*w],blob[i+4*w:i+unit]) for i in range(0,len(blob),unit)]
 train=seq[:36];test=seq[36:]
 init(len(seq)*WIDTH*HEIGHT)
 receipt={'device':device if 'device' in globals() else __import__('driver').device,'data':hashlib.sha256(blob).hexdigest(),'runs':[]}
 for seed in (42,137,256):
  rng=random.Random(seed)
  buf=struct.pack('<160f',*[rng.uniform(-.25,.25) if j%20<16 else 0 for j in range(160)])
  upload(weights,buf);zero(m,640);zero(v,640)
  start=time.perf_counter();steps=0
  for rate in [14000]*6+[6000]*6+[2000]*6+[700]*6:
   rng.shuffle(train)
   for i in range(0,36,6):
    n=prep(train[i:i+6]);zero(grad,640)
    run('mix',n,feat,weights,labels,grad,work,1)
    run('step',160,weights,grad,m,v,n,rate);steps+=1
  sync();elapsed=time.perf_counter()-start
  blob=download(weights,640)
  assert all(math.isfinite(x) for x, in struct.iter_unpack('<f',blob))
  file=Path('Motion-%d.miwi'%seed)
  file.write_bytes(blob);zero(weights,640);upload(weights,file.read_bytes())
  assert download(weights,640)==blob
  receipt['runs'].append(dict(seed=seed,steps=steps,seconds=elapsed,rmse=error(test),weights=base64.b64encode(blob).decode()))
  print(seed,receipt['runs'][-1]['rmse'])
 Path('scores.json').write_text(json.dumps(receipt))
 return receipt
if __name__=='__main__':learn()
