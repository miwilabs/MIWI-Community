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


WIDTH=262145
def worldbuffers():
 global ids,wrole,types,post,events,numwords,diary
 ids=allocate(512*2160*4);wrole=allocate(512*7);types=allocate(512*2);post=allocate(512*6*4)
 vocab=(root/'events.bin').read_bytes();numwords=len(vocab)//32
 events=allocate(len(vocab));upload(events,vocab);diary=allocate(512*16*4)
def featurize(q,seed):
 n=len(q)
 upload(raw,b''.join(q));zero(st,32*n);run('observe',n,raw,st)
 run('worldfeatures',n*2160,raw,st,ids,seed)
def trainworld(seed,short=False):
 data=(root/'train.bin').read_bytes();roles=(root/'roles.bin').read_bytes();transfers=(root/'transfers.bin').read_bytes()
 assert len(data)==49152*128 and len(roles)==49152*7 and len(transfers)==49152*2
 chunks=[(data[j*128:j*128+120],roles[j*7:j*7+7],transfers[j*2:j*2+2]) for j in range(49152)]
 rng=random.Random(seed)
 zero(w,4*COUNT);zero(m,4*COUNT);zero(v,4*COUNT)
 sync();start=time.perf_counter();step=0
 for lr in ([14000] if short else [17000,14000,11000,9000,7500,6000,4500,3000,2000,1000]):
  rng.shuffle(chunks)
  for i in range(0,len(chunks),384):
   q,r,t=zip(*chunks[i:i+384]);featurize(q,seed)
   upload(wrole,b''.join(r));upload(types,b''.join(t));zero(grad,4*WIDTH)
   run('readworld',384*6,ids,w,post)
   run('teachworld',384*2160,ids,post,wrole,types,grad)
   run('optimizer',WIDTH,w,grad,m,v,lr)
   step+=1
 sync();elapsed=time.perf_counter()-start
 buf=download(w,WIDTH*4)
 assert all(math.isfinite(x) for x, in struct.iter_unpack('<f',buf))
 print('World',seed,step,round(elapsed,3),flush=True)
 return buf,elapsed,step
def forecast(q,seed,weights):
 n=len(q);featurize(q,seed);upload(w,weights)
 run('readworld',n*6,ids,w,post)
 run('words',120*n,raw,events,tags,numwords)
 run('roster120',n*120,raw,tags)
 run('accounts',n,raw,st,tags,post,meaning,diary)
 return [[int(v) for v in e] for e in struct.iter_unpack('<16f',download(diary,n*64))]
def worldeval(q,seed,priorstr,weights):
 n=len(q)
 old=evaluate(q,seed,priorstr,(root/f'Proof-{seed}.miwi').read_bytes()[52:],(root/f'Meaning-{seed}.miwi').read_bytes()[52:])
 ledger=forecast(q,seed,weights)
 upload(parentbuf,struct.pack('<%df'%(8*n),*[z for i,y in enumerate(old['y']) for z in (int(y),0,old['mid'][i],old['path'][i],0,0,0,0)]))
 run('selecttrace',n,st,meaning,parentbuf,result,trace)
 rows=list(struct.iter_unpack('<8f',download(trace,n*32)))
 for fault in (0,1,2,3):
  run('checktrace',n,raw,trace,verdict,fault)
  flags=struct.unpack('<%df'%n,download(verdict,4*n))
  assert all(z==int(fault==0) for z in flags)
 assert all(r[3]==1-e[11] for r,e in zip(rows,ledger))
 return dict(y=''.join(str(int(r[0])) for r in rows),mid=[int(r[1]) for r in rows],path=[int(r[2]) for r in rows],used=[int(r[3]) for r in rows],prior=old['y'],priorpath=old['path'],ledger=ledger)


SIZE=196609
def setupidentity():
 global docs,fields,mask,ids2,probs,targets,bank
 n=384
 docs=allocate(n*1536);fields=allocate(n*12*8*4);mask=allocate(n*1536*4)
 ids2=allocate(n*12*512*4);probs=allocate(n*12*4);targets=allocate(n*12);bank=allocate(n*48*4)
def formatlines(s):
 lines=s.strip().splitlines()
 if not 4<=len(lines)<=11 or any(len(line.encode())>127 for line in lines):raise ValueError('outside record limits')
 return b''.join(x.encode().ljust(128) for x in lines[:-1]+['']*(11-len(lines))+[lines[-1],''])
def encode(questions,seed):
 n=len(questions);assert 1<=n<=384
 upload(docs,b''.join(questions));zero(mask,n*1536*4)
 run('bindlines',n*12,docs,fields,mask)
 run('idfeatures',n*12*512,docs,fields,mask,ids2,seed)
 run('idread',n*12,ids2,w,probs)
def teachid(seed,epochs=6):
 questions=[formatlines(s) for s in (root/'lessons.txt').read_text(encoding='utf8').strip().split('\n\n')]
 labels=(root/'targets.bin').read_bytes()
 assert len(questions)==12288 and len(labels)==len(questions)*12
 samples=list(zip(questions,[labels[i:i+12] for i in range(0,len(labels),12)]))
 rng=random.Random(seed)
 for ptr in (m,v,w):zero(ptr,SIZE*4)
 sync();start=time.perf_counter();steps=0
 for lr in [23000,17000,12000,8000,4000,2000][:epochs]:
  rng.shuffle(samples)
  for j in range(0,len(samples),128):
   q,y=zip(*samples[j:j+128]);encode(q,seed)
   upload(targets,b''.join(y));zero(grad,SIZE*4)
   run('idteach',128*12*512,ids2,probs,targets,grad)
   run('optimizer',SIZE,w,grad,m,v,lr)
   steps+=1
 sync();seconds=time.perf_counter()-start
 buf=download(w,SIZE*4)
 assert all(math.isfinite(z) for z, in struct.iter_unpack('<f',buf))
 print('Training complete',seed,seconds,steps,flush=True)
 return buf,seconds,steps
def identities(q,seed,buf):
 n=len(q);upload(w,buf);encode([formatlines(s) for s in q],seed)
 if use_relation:run('relation',12*n,docs,fields,mask,targets,stats,probs,0)
 zero(bank,n*48*4);run('ledger',n,fields,probs,bank)
 out=[]
 for vec in struct.iter_unpack('<48f',download(bank,n*48*4)):
  a=list(map(int,vec));k=a[3]
  out.append(dict(query=a[0],direction=a[1],answer=a[2],valid=a[6]==0,people=a[7],events=[a[8+j*4:11+j*4] for j in range(k)],balances=[a[4]]+a[40:40+k]))
 return out
def session(source,save):
 global modules
 initialize(source);modules={'Residual':mod};buffers(512);setup();buffers2();worldbuffers();setupidentity()
 save.mkdir(exist_ok=False)
 before=json.loads((root/'frozen.json').read_bytes())
 test=(root/'questions.txt').read_text(encoding='utf8').strip().split('\n\n')
 assert len(test)==288
 results=dict(device=device,runs=[],before=before)
 for seed in [42,137,256]:
  model,seconds,steps=teachid(seed)
  blob=struct.pack('<8sIII',b'MIWIID01',seed,6,SIZE)+hashlib.sha256((root/'Residual.ptx').read_bytes()).digest()+model
  dest=save/f'Identity-{seed}.miwi'
  with dest.open('xb') as file:file.write(blob)
  assert dest.read_bytes()==blob
  earlier=(root/f'World-{seed}.miwi').read_bytes()[52:]
  old={k:worldeval(prompts(k),seed,priorstr,earlier) for k,priorstr in before.items()}
  result=identities(test,seed,dest.read_bytes()[52:])
  blank=identities(test,seed,bytes(SIZE*4))
  results['runs'].append(dict(seed=seed,seconds=seconds,updates=steps,hash=digest(blob),previous=old,new=result,zero=blank))
  print('Scored',seed,len(test),flush=True)
 (save/'study.json').write_text(json.dumps(results,separators=(',',':')))
 print('STUDY VERIFIED',digest((save/'study.json').read_bytes()),flush=True)


use_relation=False
def teach_relation():
 global stats
 stats=allocate(65536*8);zero(stats,65536*8)
 lessons=(root/'lessons.txt').read_text(encoding='utf8').strip().split('\n\n');labels=(root/'targets.bin').read_bytes()
 for off in range(0,len(lessons),128):
  samples=[formatlines(s) for s in lessons[off:off+128]];n=len(samples)
  upload(docs,b''.join(samples));zero(mask,n*1536*4)
  run('bindlines',n*12,docs,fields,mask)
  upload(targets,labels[12*off:12*(off+n)])
  run('relation',n*12,docs,fields,mask,targets,stats,probs,1)
 return download(stats,65536*8)
