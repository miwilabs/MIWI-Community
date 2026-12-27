from pathlib import Path as P
import sys
sys.path.insert(0,str(P(__file__).resolve().parent))
from fit import *
if not __debug__:raise RuntimeError('checks require Python without -O')
d=json.loads((base/'frozen.json').read_bytes());g.initialize(code)
p,n=bank('test')
test=json.loads((base/'test.json').read_bytes())
out=g.allocate(4*n);res=g.allocate(((n+255)//256)*12);target=fp(g.download(p+21*n*4,n*4))
def predict(w,m):
 g.run('predict',n,p,w,out,0,n,0,sel["dims"],sel["units"],0,m)
 return fp(g.download(out,n*4))
sel=d['runs'][d['winner']-1]
pred=[predict(0,1),predict(0,2)]
for seed in sel['seeds']:
 w=(base/(f'run{sel["index"]:02}_'+str(seed['seed'])+'.miwi')).read_bytes()
 assert sha(w)==seed['sha256'] and len(w)==(sel['dims']+1)*sel['units']*4
 pred.append(predict(blob(w),0))
def rmse(a,t):
 raw=sum((i-j)**2 for i,j in zip(a,t))/len(t)
 wrap=sum(((i-j+180)%360-180)**2 for i,j in zip(a,t))/len(t)
 return dict(rmse=math.sqrt(raw),wrapped=math.sqrt(wrap))
offset=0;rows=[]
for clip,frames,windows in test:
 nn=windows*93
 r=[rmse(a[offset:offset+nn],target[offset:offset+nn]) for a in pred]
 m=statistics.mean(x['rmse'] for x in r[2:])
 rows.append(dict(clip=clip,n=nn,stats=r,linear=r[0]['rmse'],cubic=r[1]['rmse'],learned=m,better=m<r[0]['rmse'],winboth=m<min(r[0]['rmse'],r[1]['rmse'])))
 offset+=nn
assert offset==n
summary=dict(wins=sum(r['better'] for r in rows),both=sum(r['winboth'] for r in rows),total=len(rows))
print(summary)
print([(r['clip'][:6],round(r['learned'],3),round(r['linear'],3)) for r in rows if r['clip'].startswith('02_') or not r['better']])
save('audit.json',dict(summary=summary,clips=rows))
