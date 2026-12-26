import random
def digest(buf):return hashlib.sha256(buf).hexdigest()
COUNT=655378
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
 global raw,st,ft,act,logits,grad,dact,m,v,w,ys,prior,result,scopeft,unknown,revlabel
 # Reusable workspace. No address overlaps the frozen backbone.
 scopeft=allocate(n*480*4);unknown=allocate(n*4);revlabel=allocate(n);raw=allocate(n*120);st=allocate(32*n);ft=allocate(n*384*4)
 act=allocate(n*80);logits=allocate(n*8);grad=allocate(COUNT*4)
 dact=allocate(n*64);m=allocate(COUNT*4);v=allocate(COUNT*4)
 w=allocate(COUNT*4);ys=allocate(n*8);prior=allocate(n*4);result=allocate(32*n)
def prepare(q,seed):
 n=len(q)
 assert all(len(x)==120 for x in q)
 upload(raw,b''.join(q));zero(st,32*n)
 run('scope',480*n,raw,scopeft,seed)
 run('observe',n,raw,st);run('bindrole',n,raw,st,scopeft);run('features',384*n,raw,st,ft,seed)
def forward(n):
 run('locate',n,scopeft,w,unknown)
 run('hidden',n*16,ft,w,act)
 run('predictops',n,st,act,w,logits)
def fit(seed,aligned):
 stream=(root/'train.bin').read_bytes()
 assert len(stream)%768==0
 directions=(root/'direction.bin').read_bytes()
 assert len(directions)*128==len(stream) and set(directions)=={0,1} and len(directions)%384==0
 groups=[(stream[i*128:i*128+768],directions[i:i+6]) for i in range(0,len(directions),6)]
 for group,flags in groups:
  assert len(set(flags))==1
  assert all(group[j+120:j+127]==group[120:127] and group[j+127]==j//128 for j in range(0,768,128))
 rng=random.Random(seed)
 run('initweight',COUNT,w,seed)
 zero(m,COUNT*4);zero(v,COUNT*4)
 step=0;sync();start=time.perf_counter()
 for lr in RATE:
  rng.shuffle(groups)
  for offset in range(0,len(groups),64):
   batch=groups[offset:offset+64]
   block=b''.join(x for x,_ in batch);n=len(block)//128
   flags=b''.join(y for _,y in batch)
   upload(revlabel,flags)
   prepare([block[i:i+120] for i in range(0,len(block),128)],seed)
   lab=bytearray(b''.join(block[i+120:i+128] for i in range(0,len(block),128)))
   # Recover the action itself, independent of the direction of the query.
   for i,flag in enumerate(flags):
    j=i*8
    if flag:
     lab[j+1]^=1
     if lab[j+4]!=2:lab[j+4]^=1
   upload(ys,bytes(lab))
   zero(grad,COUNT*4);zero(dact,64*n)
   forward(n)
   run('teach',n*480,scopeft,unknown,revlabel,grad)
   run('reverse',n,ys,act,w,logits,grad,dact,revlabel,aligned)
   run('scatter',n*384,ft,grad,dact)
   run('optimizer',COUNT,w,grad,m,v,lr)
   step+=1
 sync()
 elapsed=time.perf_counter()-start
 buf=download(w,COUNT*4)
 if not all(math.isfinite(x) for (x,) in struct.iter_unpack('<f',buf)):raise ValueError('Nonfinite parameter')
 print('Fit',seed,'alignment',aligned,'steps',step,round(elapsed,3),'s',flush=True)
 return buf,elapsed,step
def infer(q,seed,basepred,neutral=False,ablate=False):
 n=len(q);prepare(q,seed)
 upload(prior,struct.pack('<%df'%n,*map(int,basepred)))
 if neutral: upload(logits,struct.pack('<f',0.5)*(2*n))
 else:
  forward(n)
  if not ablate:run("inverse",2*n,unknown,logits)
 run('solve',n,st,logits,prior,result)
 r=list(struct.iter_unpack('<8f',download(result,n*32)))
 scores=list(struct.iter_unpack('<2f',download(logits,8*n)))
 assert all(1<=a[4]<=3 and a[7]>0 for a in r)
 return dict(direction=[round(x,6) for x, in struct.iter_unpack('<f',download(unknown,n*4))],protected=''.join(str(int(a[0])) for a in r),free=''.join(str(int(a[1])) for a in r),
     steps=[int(a[4]) for a in r],mid=[int(a[2]) for a in r],path=[int(a[3]) for a in r],
     feasible=[int(a[5]) for a in r],prob=[[round(x,6),round(y,6)] for x,y in scores])
def setup():
 global parentbuf,tags,claim,trace,dictbuf,verdict,nentries
 n=512
 parentbuf=allocate(32*n);tags=allocate(n*480);claim=allocate(n*8)
 trace=allocate(n*32);verdict=allocate(n*4)
 lex=(root/'cues.bin').read_bytes()
 assert len(lex)%32==0
 nentries=len(lex)//32;dictbuf=allocate(len(lex));upload(dictbuf,lex)
def decide(q,seed,before,new,priorweights):
 n=len(q)
 upload(w,priorweights)
 parent=infer(q,seed,before)
 upload(parentbuf,download(result,n*32))

 upload(w,new)
 proposed=infer(q,seed,before)
 # Save candidate and run literal event classifier separately.
 forward(n)
 run('lex',120*n,raw,dictbuf,tags,nentries)
 run('witness',n,st,tags,claim,logits,scopeft)
 run('selecttrace',n,st,claim,parentbuf,result,trace)
 rows=list(struct.iter_unpack('<8f',download(trace,n*32)))
 checks=[]
 for mode in range(4):
  run('checktrace',n,raw,trace,verdict,mode)
  flags=struct.unpack('<%df'%n,download(verdict,4*n))
  checks.append(sum(map(int,flags)))
  if mode==0 and not all(flags):raise ValueError('Invalid trace, reject')
  if mode in (1,2) and any(flags):raise ValueError('Missed fault')
 ans=''.join(str(int(r[0])) for r in rows)
 assert all(int(d)==r[5] for r,d in zip(rows,parent['protected']))
 return dict(protected=ans,mid=[int(r[1]) for r in rows],path=[int(r[2]) for r in rows],witness=[int(r[3]) for r in rows],
     parent=parent['protected'],parentpath=parent['path'],parentmid=parent['mid'],parentfree=parent['free'],candidate=proposed['protected'],
     candidatefree=proposed['free'],direction=proposed['direction'],checks=checks,neutral=infer(q,seed,before,True)['protected'])
def loadparent(seed):
 buf=(root/('Direction-%d-1.miwi'%seed)).read_bytes()
 assert len(buf)==52+4*COUNT and struct.unpack('<8sIII',buf[:20])==(b'MIWIDIR1',seed,1,COUNT)
 return buf[52:]
def buffers2():
 global lang,meaning,reportbuf,codes
 blob=(root/'lexicon.bin').read_bytes()
 lang=allocate(len(blob));upload(lang,blob);codes=len(blob)//32
 meaning=allocate(512*8);reportbuf=allocate(512*32)
def evaluate(q,seed,priorstr,previous,weights):
 n=len(q)
 old=decide(q,seed,priorstr,previous,loadparent(seed))
 upload(w,weights)
 candidate=infer(q,seed,priorstr)
 forward(n)
 run('words',120*n,raw,lang,tags,codes)
 run('ground',n,raw,st,tags,scopeft,logits,unknown,meaning,reportbuf)
 evidence=list(struct.iter_unpack('<8f',download(reportbuf,n*32)))
 # Keep incumbent path as well as digit, except for a proposed grounding.
 upload(parentbuf,struct.pack('<%df'%(8*n),*[z for i,y in enumerate(old['protected']) for z in (int(y),0,old['mid'][i],old['path'][i],0,0,0,0)]))
 run('selecttrace',n,st,meaning,parentbuf,result,trace)
 rows=list(struct.iter_unpack('<8f',download(trace,n*32)))
 run('checktrace',n,raw,trace,verdict,0)
 flags=struct.unpack('<%df'%n,download(verdict,4*n))
 if not all(flags):raise ValueError('Nonreversible output')
 return dict(y=''.join(str(int(r[0])) for r in rows),mid=[int(r[1]) for r in rows],path=[int(r[2]) for r in rows],changed_by_evidence=[int(r[3]) for r in rows],prior=old['protected'],priorpath=old['path'],neural=candidate['free'],neutral=old['neutral'],learnt_path=candidate['path'],evidence=[[int(z) for z in e[:7]] for e in evidence],rev=candidate['direction'])


def run_study(source,save,batch=8):
 global modules
 initialize(source);modules={'Residual':mod}
 dims(batch,source/'miwi_404m_stage2.pt');module('Core48');reset()
 buffers(512);setup();buffers2()
 names=['old-train','old-anchor','old-test','unseen','tasks','stress','blind','fresh','challenge']
 save.mkdir(exist_ok=False)
 rawq={s:prompts(s) for s in names}
 cached=json.loads((source/'frozen.json').read_text())
 before={s:cached[s] if s in cached else frozen(s,q) for s,q in rawq.items()}
 assert len(before['challenge'])==288
 module('Residual')
 info=dict(device=device,backbone='Genesis 404M frozen',rows=(root/'train.bin').stat().st_size//128,epochs=len(RATE),params=COUNT,before=before,runs=[])
 for seed in (42,137,256):
  buf,seconds,steps=fit(seed,1)
  model=struct.pack('<8sIII',b'MIWIMNG1',seed,1,COUNT)+hashlib.sha256((root/'Residual.ptx').read_bytes()).digest()+buf
  file=save/f'Meaning-{seed}.miwi'
  with file.open('xb') as handle:handle.write(model)
  restored=file.read_bytes()
  assert model==restored
  zero(w,COUNT*4);upload(w,restored[52:]);assert download(w,COUNT*4)==buf
  row=dict(seed=seed,checkpoint=file.name,sha=digest(model),bytes=len(model),seconds=seconds,updates=steps,predictions={})
  previous=(source/f'Proof-{seed}.miwi').read_bytes()[52:]
  for s,q in rawq.items():
   row['predictions'][s]=evaluate(q,seed,before[s],previous,restored[52:])
  info['runs'].append(row)
  print('Trace replay complete',seed,[sum(z['changed_by_evidence']) for z in row['predictions'].values()],flush=True)
 (save/'study.json').write_text(json.dumps(info,separators=(',',':')))
 print('STUDY VERIFIED',len(info['runs']),digest((save/'study.json').read_bytes()),flush=True)
 return info




