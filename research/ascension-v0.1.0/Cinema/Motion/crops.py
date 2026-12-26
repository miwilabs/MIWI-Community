from pathlib import Path
import json,hashlib,random
raw=Path('../Visual/sky.rgb').read_bytes()
assert len(raw)==128*72*288*3
# Last temporal window of each shot is disjoint from all fit frames.
seen=set();hold=set();rows=[]
for test in (False,True):
 for shot,(a,b) in enumerate([(0,72),(72,144),(144,240),(240,288)]):
  count=3 if test else 9
  for j in range(count):
   t=b-14+j*5 if test else a+3+int((b-a-25)*j/8)
   frames=[t-3,t-1,t+1,t+3,t]
   assert min(frames)>=a and max(frames)<b
   (hold if test else seen).update(frames)
   rng=random.Random(731+shot*93+t)
   x=rng.randrange(8,89);y=rng.randrange(4,44)
   rows.append(dict(test=test,frames=frames,x=x,y=y))
assert not seen&hold
def stripes(row):
 for t in row['frames']:
  for y in range(row['y'],row['y']+24):
   off=((t*72+y)*128+row['x'])*3
   yield raw[off:off+96]
Path('clips.bin').write_bytes(b''.join(b''.join(stripes(r)) for r in rows))
Path('split.json').write_text(json.dumps(dict(source=hashlib.sha256(raw).hexdigest(),samples=rows,shared_frames=sorted(seen&hold)),indent=1))
