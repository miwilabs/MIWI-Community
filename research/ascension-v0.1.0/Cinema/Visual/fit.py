from driver import *
import random
def load(p):
 d=Path(p+'.bin').read_bytes()
 dev=allocate(len(d));upload(dev,d)
 return dev,len(d)//20,sum((t[0]*64)**2 for t in struct.iter_unpack('<f',b''.join(d[k:k+4] for k in range(16,len(d),20))))/(len(d)//20)
initialize(Path('.'));x,n,b0=load('training');y,q,b1=load('heldout')
out=allocate(n*4);w,grad,m,v=[allocate(160) for _ in range(4)]
rows=[]
for seed in (42,137,256):
 rng=random.Random(seed);upload(w,struct.pack('<40f',*[rng.normalvariate(0,.22) for _ in range(40)]))
 zero(m,160);zero(v,160)
 for lr in (18000,12000,8000,6000,4000,2500,2000,1000):
  batches=list(range(0,n,512));rng.shuffle(batches)
  for off in batches:
   zero(grad,160);run('fit',512,x,w,out,grad,off,1);run('step',40,w,grad,m,v,lr)
 model=download(w,160);Path('detail-%d.miwi'%seed).write_bytes(model)
 def test(a,b):
  run('fit',b,a,w,out,grad,0,0)
  return sum((e*64)**2 for e, in struct.iter_unpack('<f',download(out,b*4)))/b
 train=test(x,n);heldout=test(y,q)
 rows.append(dict(seed=seed,device=__import__('driver').device,baselineTrain=b0,baselineTest=b1,trainMSE=train,testMSE=heldout,testPSNR=10*math.log10(255**2/heldout),relativeGain=1-heldout/b1,model=hashlib.sha256(model).hexdigest()))
 print(rows[-1])
Path('detail.json').write_text(json.dumps(rows,indent=2))

