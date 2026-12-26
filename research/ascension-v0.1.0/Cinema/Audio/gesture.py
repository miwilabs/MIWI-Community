from pathlib import Path
import random,struct,math,json,time,hashlib,subprocess,statistics,array
E=Path('../../World/Engine')
exec((E/'bridge.py').read_text(encoding='utf8').split('def dims(')[0].replace('Residual.ptx','Genesis.ptx'))
# Original control shapes, captured as vectors of time and desired intensity.
shape=[
 [(0,0),(.009,1),(.04,.84),(.14,.56),(.35,.30),(.65,.12),(1,0)], # ringing metal
 [(0,0),(.074,.42),(.25,.72),(.48,.91),(.72,.68),(.84,.49),(1,0)], # strings
 [(0,0),(.012,.92),(.08,.76),(.19,.56),(.42,.32),(.8,.11),(1,0)], # pluck
 [(0,0),(.015,.98),(.09,.83),(.23,.66),(.38,.45),(.6,.23),(.74,.12),(1,0)], # body
 [(0,0),(.18,.055),(.32,.14),(.50,.3),(.73,.77),(.87,.97),(.95,.45),(1,0)], # air pass
 [(0,0),(.04,.12),(.10,.54),(.18,.9),(.24,1),(.38,.74),(.57,.63),(.84,.11),(1,0)], # water break
 [(0,0),(.095,.32),(.21,.88),(.34,.96),(.55,.68),(.72,.8),(.83,.53),(.95,.13),(1,0)], # sung breath
 [(0,0),(.11,.37),(.25,.84),(.42,.96),(.63,.87),(.81,.45),(.92,.19),(1,0)], # inhalation
]
def ideal(k,x,v):
 for (a,h),(b,g) in zip(shape[k],shape[k][1:]):
  if x<=b:
   t=(x-a)/(b-a)
   z=h+(g-h)*(t*t*(3-2*t))
   return z*(.85+.15*v+v*(.075-.22*x))*(1+.028*math.sin(15*x+2*v+k))
def make(seed,n):
 rng=random.Random(seed)
 rows=[]
 for k in range(8):
  for tr in range(n):
   v=2*(tr+rng.random())/n-1
   swing=rng.uniform(-.026,.026);level=rng.uniform(.955,1.045)
   for i in range(96):
    x=(i+rng.random())/96
    y=level*ideal(k,x+x*(1-x)*swing,v)
    rows.extend((k,x,v,y))
 return array.array('f',rows).tobytes()
def arr(b):
 a=array.array('f');a.frombytes(b);return a
def sha(b):return hashlib.sha256(b).hexdigest()
W=8*192
def fit():
 initialize(Path('.'))
 nt=40*8*96;ne=12*8*96
 tr=allocate(nt*16);hold=allocate(ne*16);err=allocate(nt*4)
 grad=allocate(W*4);w=allocate(W*4)
 test=make(99175,12);upload(hold,test)
 scores=[]
 models=[]
 for seed in (42,137,256):
  t=time.perf_counter()
  training=make(seed,40);upload(tr,training);zero(w,W*4)
  def evaluate():
   run('residual',ne,hold,w,err)
   d=arr(download(err,ne*4))
   return math.sqrt(statistics.mean(y*y for y in d))
  means=[statistics.mean(arr(training)[k*40*96*4+3:(k+1)*40*96*4:4]) for k in range(8)]
  upload(w,array.array('f',[val for x in means for j in range(96) for val in [x,0]]).tobytes())
  const=evaluate()
  for epoch in range(80):
   zero(grad,W*4);run('residual',nt,tr,w,err);run('derive',nt,tr,err,grad);run('update',W,w,grad)
  error=evaluate();buf=download(w,W*4)
  assert error<const and all(math.isfinite(y) for y in arr(buf))
  models.append(arr(buf));Path(f'gesture-{seed}.miwi').write_bytes(buf)
  scores.append(dict(seed=seed,constant_rmse=const,learned_rmse=error,fit_with_data_seconds=time.perf_counter()-t,params=W,train_sha=sha(training),checkpoint_sha=sha(buf)))
 mean=array.array('f',list(map(statistics.mean,zip(*models)))).tobytes()
 Path('gesture.miwi').write_bytes(mean);upload(w,mean)
 receipt=dict(iteration=5,device=device,source='original hand-drawn synthetic control curves, no audio samples',families=8,train_per_seed=320,holdout_curves=96,points_per_curve=96,holdout_sha=sha(test),epochs=80,rows=scores,ensemble_rmse=evaluate(),model_sha=sha(mean),bytes=len(mean),limits='Same gesture families, new intensities and timing perturbations. No claim about music or listening quality.')
 Path('05-training.json').write_text(json.dumps(receipt,indent=2))
 print([(r['seed'],r['constant_rmse'],r['learned_rmse']) for r in scores],receipt['ensemble_rmse'])
if __name__=='__main__':fit()

