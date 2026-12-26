import random
def digest(buf):return hashlib.sha256(buf).hexdigest()
COUNT=524304
RATE=(22000,18000,15000,12000,9000,7000,5000,3500,2000,1200)
def module(name):
 global mod
 funcs.clear()
 if name not in modules:
  handle=P()
  cuop('ModuleLoadData',R(handle),(root/(name+'.ptx')).read_bytes())
  modules[name]=handle
 mod=modules[name]
def frozen(name,questions):
 global T
 width=48 if name.startswith('old-') else 128
 module('Core'+str(width))
 T=B*width
 assert len(questions)%B==0
 logits=[]
 for i in range(0,len(questions),B):
  x=b''.join(q[-width:].rjust(width,b' ') for q in questions[i:i+B])
  assert len(x)==T
  s=execute(x)
  logits.extend([s[j:j+10] for j in range(0,len(s),10)])
 guesses=''.join(str(max(range(10),key=r.__getitem__)) for r in logits)
 print('Genesis',name,len(guesses),digest(guesses.encode())[:12],flush=True)
 return guesses
def prompts(s):
 d=(root/(s+'.bin')).read_bytes()
 size=121 if s=='stress' else 128
 assert len(d)%size==0
 return [d[i:i+120] for i in range(0,len(d),size)]
def buffers(n):
 global raw,st,ft,act,logits,grad,dact,m,v,w,ys,prior,result
 # Reusable workspace. No address overlaps the frozen backbone.
 raw=allocate(n*120);st=allocate(32*n);ft=allocate(n*384*4)
 act=allocate(n*80);logits=allocate(n*8);grad=allocate(COUNT*4)
 dact=allocate(n*64);m=allocate(COUNT*4);v=allocate(COUNT*4)
 w=allocate(COUNT*4);ys=allocate(n*8);prior=allocate(n*4);result=allocate(32*n)
def prepare(q,seed):
 n=len(q)
 assert all(len(x)==120 for x in q)
 upload(raw,b''.join(q));zero(st,32*n)
 run('observe',n,raw,st);run('features',384*n,raw,st,ft,seed)
def forward(n):
 run('hidden',n*16,ft,w,act)
 run('predictops',n,st,act,w,logits)
def fit(seed,aligned):
 stream=(root/'train.bin').read_bytes()
 assert len(stream)%768==0
 groups=[stream[i:i+768] for i in range(0,len(stream),768)]
 for group in groups:
  assert all(group[j+120:j+127]==group[120:127] and group[j+127]==j//128 for j in range(0,768,128))
 rng=random.Random(seed)
 run('initweight',COUNT,w,seed)
 zero(m,COUNT*4);zero(v,COUNT*4)
 step=0;sync();start=time.perf_counter()
 for lr in RATE:
  rng.shuffle(groups)
  for offset in range(0,len(groups),64):
   block=b''.join(groups[offset:offset+64]);n=len(block)//128
   prepare([block[i:i+120] for i in range(0,len(block),128)],seed)
   upload(ys,b''.join(block[i+120:i+128] for i in range(0,len(block),128)))
   zero(grad,COUNT*4);zero(dact,64*n)
   forward(n)
   run('reverse',n,ys,act,w,logits,grad,dact,aligned)
   run('scatter',n*384,ft,grad,dact)
   run('optimizer',COUNT,w,grad,m,v,lr)
   step+=1
 sync()
 elapsed=time.perf_counter()-start
 buf=download(w,COUNT*4)
 if not all(math.isfinite(x) for (x,) in struct.iter_unpack('<f',buf)):raise ValueError('Nonfinite parameter')
 print('Fit',seed,'alignment',aligned,'steps',step,round(elapsed,3),'s',flush=True)
 return buf,elapsed,step
def infer(q,seed,basepred,neutral=False):
 n=len(q);prepare(q,seed)
 upload(prior,struct.pack('<%df'%n,*map(int,basepred)))
 if neutral: upload(logits,struct.pack('<f',0.5)*(2*n))
 else:forward(n)
 run('solve',n,st,logits,prior,result)
 r=list(struct.iter_unpack('<8f',download(result,n*32)))
 scores=list(struct.iter_unpack('<2f',download(logits,8*n)))
 assert all(1<=a[4]<=3 and a[7]>0 for a in r)
 return dict(protected=''.join(str(int(a[0])) for a in r),free=''.join(str(int(a[1])) for a in r),
     steps=[int(a[4]) for a in r],mid=[int(a[2]) for a in r],path=[int(a[3]) for a in r],
     feasible=[int(a[5]) for a in r],prob=[[round(x,6),round(y,6)] for x,y in scores])
def score(s,r,p):
 # Ground truth is opened separately from the prediction routine.
 data=(root/(s+'.bin')).read_bytes()
 ans=data[120::121].decode() if s=='stress' else ''.join(map(str,data[126::128]))
 assert len(p)==len(ans)==len(r['protected'])
 def hits(st):return sum(a==b for a,b in zip(st,ans))
 fixed=sum(a!=b and c==b for a,b,c in zip(p,ans,r['protected']))
 lost=sum(a==b and c!=b for a,b,c in zip(p,ans,r['protected']))
 return dict(n=len(ans),base=hits(p),protected=hits(r['protected']),free=hits(r['free']),fixed=fixed,lost=lost,revisit=r['steps'].count(3))
def run_study(source,save,batch=8):
 global modules
 initialize(source);modules={'Residual':mod}
 dims(batch,source/'miwi_404m_stage2.pt');module('Core48');reset()
 buffers(512)
 names=['old-train','old-anchor','old-test','unseen','tasks','stress']
 save.mkdir(exist_ok=False)
 rawq={s:prompts(s) for s in names}
 before={s:frozen(s,q) for s,q in rawq.items()}
 original=json.loads((root/'baseline.json').read_text())['predictions']
 assert all(before['old-'+s]==r['pred'] for s,r in original.items())
 module('Residual')
 info=dict(device=device,backbone='Genesis 404M frozen',rows=(root/'train.bin').stat().st_size//128,epochs=len(RATE),params=COUNT,before=before,
  hashes={p.name:digest(p.read_bytes()) for p in root.iterdir() if p.suffix in ('.bin','.ptx','.z0','.slots')},runs=[])
 for seed in (42,137,256):
  for aligned in (0,1):
   buf,seconds,steps=fit(seed,aligned)
   model=struct.pack('<8sIII',b'MIWIRES1',seed,aligned,COUNT)+hashlib.sha256((root/'Residual.ptx').read_bytes()).digest()+buf
   file=save/f'Reason-{seed}-{aligned}.miwi'
   with file.open('xb') as handle:handle.write(model)
   restored=file.read_bytes()
   assert model==restored
   zero(w,COUNT*4);upload(w,restored[52:]);assert download(w,COUNT*4)==buf
   row=dict(seed=seed,align=aligned,checkpoint=file.name,sha=digest(model),bytes=len(model),seconds=seconds,updates=steps,metrics={},predictions={})
   for s,q in rawq.items():
    r=infer(q,seed,before[s]);row['predictions'][s]=r
    measures=score(s,r,before[s])
    if aligned:measures['neutral']=score(s,infer(q,seed,before[s],True),before[s])['protected']
    row['metrics'][s]=measures
   print('Scores',seed,aligned,[(s,z['base'],z['protected'],z['lost']) for s,z in row['metrics'].items()],flush=True)
   info['runs'].append(row)
   (save/'study.json').write_text(json.dumps(info,separators=(',',':')))
 print('STUDY VERIFIED',len(info['runs']),digest((save/'study.json').read_bytes()),flush=True)
 return info
