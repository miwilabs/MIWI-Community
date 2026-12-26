"""Contextual inference. Never interprets instructions as code."""
import argparse,os,json,shutil,subprocess
from pathlib import Path
assert __debug__
args=argparse.ArgumentParser()
args.add_argument('story',type=Path)
args.add_argument('--render',type=Path,help='A new folder for a 3-person, 6-event short')
args.add_argument('--width',choices=['768','1280'],default='1280')
opt=args.parse_args()
text=opt.story.read_text(encoding='utf-8-sig').strip()
if opt.render: dest=opt.render.resolve()
here=Path(__file__).resolve().parent
os.chdir(here)
exec(Path('bridge.py').read_text(encoding='utf8')+'\n'+Path('fit.py').read_text(encoding='utf8'))
assert digest(Path('Residual.ptx').read_bytes())=='b14bb1f4ce15a079c2ca2d1b95d2950d998fa215bb4e4fc0040316e9a54ce26a'
names=[s.strip() for s in text.splitlines()[0].split('&')]
if not 3<=len(names)<=5 or len(set(names))!=len(names) or not all(n.isascii() and n.isalpha() for n in names):raise SystemExit('Provide three to five distinct single-word ASCII names on the first line separated by &.')
initialize(here);buffers(512);setupidentity()
stats=allocate(65536*8);relation_bytes=Path('relations.bin').read_bytes()
assert len(relation_bytes)==65536*8
upload(stats,relation_bytes);use_relation=True
outcomes=[]
for seed in (42,137,256):
 rec={'seed':seed,'hash':json.loads((here.parents[1]/'weights.json').read_bytes())[f'Identity/Results/Identity-{seed}.miwi']['sha256']}
 i=rec['seed'];model=Path('../Results/Identity-%d.miwi'%i).read_bytes()
 if digest(model)!=rec['hash']: raise ValueError('Identity checkpoint mismatch')
 outcomes.append(identities([text],i,model[52:])[0])
z=outcomes[0]
if not z['valid'] or z['people']!=len(names) or any(x!=z for x in outcomes):raise SystemExit('Ambiguous transfer, duplicate step, mismatched query or disagreement. No movie created.')
print(json.dumps(dict(names=names,**z),indent=2))
if opt.render:
 if len(names)!=3 or len(z['events'])!=6 or not all(1<=e[2]<=3 for e in z['events']):raise SystemExit('Rendering supports three participants, six events, one to three units per event.')
 dest.mkdir(exist_ok=False)
 for name in ('Genesis.ptx','driver.py','render.py','suite.cjs','mux.cjs'):
  shutil.copyfile(here.parent/'Media'/name,dest/name)
 (dest/'timeline.json').write_text(json.dumps(dict(names=names,events=z['events'])))
 (dest/'story.txt').write_text(text,encoding='utf8')
 subprocess.run(['node','suite.cjs'],cwd=dest,check=True)
 subprocess.run([sys.executable,'-B','render.py',opt.width],cwd=dest,check=True)
 print(dest/'Exchange.mov')

