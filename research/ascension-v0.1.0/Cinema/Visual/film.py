from driver import *
initialize(Path('.'))
w,h=1280,720;n=w*h
raw,buf,out,weight=[allocate(x) for x in (4*n,12*n,4*n,160)]
seed=42
model=Path(f'detail-{seed}.miwi').read_bytes()
assert len(model)==160
upload(weight,model)
child=subprocess.Popen(['node','mux.cjs',str(w),str(h)],stdin=subprocess.PIPE)
diff=0;total=0;rows=[]
with Path('base.rgb').open('rb') as file:
 for i in range(288):
  data=file.read(4*n);assert len(data)==4*n
  upload(raw,data);run('splitrgb',n,raw,buf);run('detail',n,buf,out,weight,w,h)
  enhanced=download(out,4*n)
  child.stdin.write(enhanced)
  if i%24==0 or i in (42,81,120,179,264):
   print('Frame',i,flush=True)
   rows.append(dict(frame=i,raw=hashlib.sha256(data).hexdigest(),refined=hashlib.sha256(enhanced).hexdigest()))
child.stdin.close();assert child.wait()==0
Path('applied.json').write_text(json.dumps(dict(seed=seed,checkpoint=hashlib.sha256(model).hexdigest(),samples=rows),indent=2))
