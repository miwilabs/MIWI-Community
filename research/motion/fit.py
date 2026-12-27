from pathlib import Path as P
import array,datetime,hashlib,json,math,random,statistics,sys,time,os
code=P(__file__).resolve().parent
base=code/'outputs'
sys.path.insert(0,str(code))
import driver as g
data=code/'local'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(phase,note):
 print(utc(),phase,note,flush=True)
 with (base/'events.jsonl').open('a') as f:print(json.dumps(dict(phase=phase,note=note,utc=utc())),file=f)
def save(name,doc):
 tmp=base/(name+'.tmp')
 tmp.write_text(json.dumps(doc,indent=1));tmp.replace(base/name)
def sha(b):return hashlib.sha256(b).hexdigest()
def fp(v):return array.array('f',v)
def blob(b):
 p=g.allocate(len(b));g.upload(p,b);return p
def release(*args):
 for p in args:g.cuop('MemFree_v2',g.H(p))
def split(clip):
 subject=int(clip.split('_')[0])
 if subject in (2,14,38,61,74,79,82,90):return 'test'
 if subject in (5,10,19,18,49,64,76,85):return 'validation'
 return 'train'
def bank(which):
 raw=fp([]);rows=[];manifest=[]
 for x in json.loads((data/'receipts.json').read_text()):
  if split(x['file'])!=which:continue
  p=(data/x['file']).resolve()
  if p.parent!=data.resolve():raise ValueError('invalid path')
  b=p.read_bytes()
  if sha(b)!=x['sha256'] or x['fps'] not in (30,60,120):raise ValueError('input mismatch')
  v=b.split(b'Frame Time:')[1].splitlines()[1:]
  start=len(raw)//96
  assert len(v)==x['n']
  for line in v:
   a=line.split();assert len(a)==96
   raw.extend(map(float,a))
  count=len(rows);step=x['fps']//30
  for h in (step*2,step*4,step*6):
   for t in range(h,len(v)-2*h,step):rows.append((start+t,h))
  manifest.append((x['file'],len(v),len(rows)-count))
 if which=='train':random.Random(2070).shuffle(rows)
 if not rows or len(raw)>2**24*96 or len(rows)>120000:raise ValueError('expected 1 to 120000 windows per split')
 if not all(map(math.isfinite,raw)):raise ValueError('nonfinite input')
 n=len(rows)*93;buf=g.allocate(n*22*4)
 s=blob(raw.tobytes());r=blob(fp(i for p in rows for i in p).tobytes())
 g.run('features',n,s,r,buf)
 g.sync();release(s,r)
 # Independently check angle features and targets on the first 93 coordinates.
 def wrap(a):return a-360 if a>180 else a+360 if a< -180 else a
 t,h=rows[0]
 for i,k in ((0,-h),(1,h),(2,h*2),(20,h),(21,h//2)):
  vals=fp(g.download(buf+i*n*4,93*4))
  for j,v in enumerate(vals):
   p=t*96+j+3
   ref=wrap(raw[p]-raw[p-h*96]) if i==0 else wrap(raw[p+k*96]-raw[p+(0 if i!=2 else h*96)])
   assert abs(v-ref/(8 if i<3 else 2 if i==20 else 1))<0.001,(i,j,v,ref)
 log(which,f'{len(manifest)} clips, {len(rows)} windows, {n} angle targets. Independent labels verified.')
 save(which+'.json',manifest)
 return buf,n
def score(b,w,d,u,mode=0):
 p,n=b;blocks=(n+255)//256
 g.run('predict',n,p,w,out,back,n,0,d,u,0,mode)
 g.run('metric',n,p,out,out,res,n,0,0)
 a=fp(g.download(res,blocks*12))
 return dict(rmse=math.sqrt(math.fsum(a[::3])/n),mae=math.fsum(a[1::3])/n)
def fit(d,u,rate,seed):
 rnd=random.Random(seed);p=(d+1)*u
 init=fp(rnd.normalvariate(0,0.13 if i%(d+1)!=d else 0.05) for i in range(p)).tobytes()
 w=blob(init);m=g.allocate(p*4);v=g.allocate(p*4);g.zero(m,4*p);g.zero(v,4*p)
 n=train[1];starts=list(range(0,n,batch));curve=[];t0=time.monotonic()
 for decay in (1,.85,.7,.6,.5,.4,.3,.2,.15,.10,.06,.03):
  rnd.shuffle(starts)
  for i,at in enumerate(starts):
   count=min(batch,n-at)
   g.run('predict',count,train[0],w,out,back,n,at,d,u,1,0)
   g.grid('update',p,train[0],back,w,m,v,n,at,d,u,int(rate*decay),count)
   if i%16==0:g.sync();time.sleep(.006)
  z=score(valid,w,d,u)
  assert math.isfinite(z['rmse'])
  curve.append(z)
  if len(curve)==1 or z['rmse']<best['rmse']:best=z;weights=g.download(w,p*4);epoch=len(curve)
  if (base/'pause').exists():raise SystemExit('paused by office')
 release(w,m,v)
 return dict(seed=seed,seconds=round(time.monotonic()-t0,3),curve=curve,epoch=epoch,best=best,sha256=sha(weights)),weights
if __name__=='__main__':
 if not __debug__:raise RuntimeError('checks require Python without -O')
 batch=8192
 base.mkdir(exist_ok=False)
 g.initialize(code)
 train=bank('train');valid=bank('validation')
 out=g.allocate(4*max(batch,valid[1]));res=g.allocate(((valid[1]+255)//256)*12);back=g.allocate(batch*8*48)
 seedset=(42,137,256)
 doc=dict(device=g.device,ptx=sha((code/'Genesis.ptx').read_bytes()),source=sha((code/'Genesis.z0').read_bytes()),train=train[1],validation=valid[1],seeds=seedset,batch=batch,linear=score(valid,0,0,0,1),cubic=score(valid,0,0,0,2),runs=[])
 save('results.json',doc)
 log('controls',str(doc['linear'])+' / '+str(doc['cubic']))
 for d in (8,14,20):
  for u in (8,24,48):
   for rate in (1200,3200,6800):
    idx=len(doc['runs'])+1
    run=dict(index=idx,dims=d,units=u,rate=rate,seeds=[])
    for seed in seedset:
     z,weights=fit(d,u,rate,seed)
     (base/f'run{idx:02}_{seed}.miwi').write_bytes(weights)
     run['seeds'].append(z)
    for metric in ('rmse','mae'):run[metric]=statistics.mean(z['best'][metric] for z in run['seeds'])
    doc['runs'].append(run)
    save('results.json',doc)
    log('trial',f'{idx:02}/27 | {d} inputs, {u} hidden, step {rate/1e6:g}, 3 seeds, validation RMSE {run["rmse"]:.4f} degrees / MAE {run["mae"]:.4f}.')
 winner=min(doc['runs'],key=lambda r:(r['rmse'],r['mae']))
 doc['winner']=winner['index']
 save('frozen.json',doc)
 release(train[0],valid[0],out,res)
 test=bank('test')
 out=g.allocate(4*test[1]);res=g.allocate(((test[1]+255)//256)*12)
 hold=dict(winner=winner['index'],n=test[1],linear=score(test,0,0,0,1),cubic=score(test,0,0,0,2),seeds=[])
 for row in winner['seeds']:
  b=(base/f'run{winner["index"]:02}_{row["seed"]}.miwi').read_bytes()
  assert sha(b)==row['sha256']
  w=blob(b);hold['seeds'].append(score(test,w,winner['dims'],winner['units']));release(w)
 save('holdout.json',hold)
 log('holdout',str(hold))
