from pathlib import Path
import hashlib, json, struct, wave
assert __debug__
def read(s):return Path(s).read_bytes()
def digest(d):return hashlib.sha256(d).hexdigest()
def u32(data,i):return struct.unpack_from('>I',data,i)[0]
def atoms(data):
 i=0
 while i<len(data):
  w=u32(data,i)
  assert 7<w<=len(data)-i
  yield data[i+4:i+8],data[i+8:i+w]
  i+=w
 assert i==len(data)
mov=read('Exchange.mov')
a=dict(atoms(mov));assert list(a)==[b'ftyp',b'mdat',b'moov']
video,audio=[d for tag,d in atoms(a[b'moov']) if tag==b'trak']
def samples(data):
 for key in [b'mdia',b'minf',b'stbl']:data=dict(atoms(data))[key]
 tb=dict(atoms(data))
 assert u32(tb[b'stco'],4)==288
 return tb,struct.unpack_from('>288I',tb[b'stco'],8)
v,voff=samples(video);s,soff=samples(audio)
assert b'jpeg' in v[b'stsd'] and b'sowt' in s[b'stsd']
assert struct.unpack_from('>II',v[b'stts'],8)==(288,2000)
assert struct.unpack_from('>II',s[b'stts'],8)==(576000,1)
sizes=struct.unpack_from('>288I',v[b'stsz'],12)
frames=[mov[i:i+w] for i,w in zip(voff,sizes,strict=True)]
assert len(set(frames))==288
for i,img in enumerate(frames):
 assert img.startswith(b'\xff\xd8') and img.endswith(b'\xff\xd9') and voff[i]+len(img)==soff[i]
 if i in (21,119,207):assert img==read(f'still-{i}.jpg')
 if i<287:assert soff[i]+8000==voff[i+1]
audio=b''.join(mov[i:i+8000] for i in soff)
with wave.open('Exchange.wav','rb') as f:
 assert (f.getnchannels(),f.getframerate(),f.getnframes())==(2,48000,576000)
 assert f.readframes(576000)==audio
assert digest(audio)=='2e9e3913d2df4facaa8245db3760c14d507b153d61bdd36df69095a41dc6fff8'
d=json.loads(read('timeline.json'));report=json.loads(read('sound.json'))
assert report['hash']==digest(read('Exchange.wav'))
for i,((src,dst,q),cue) in enumerate(zip(d['events'],report['accents'],strict=True)):
 assert [cue['from'],cue['to'],cue['count']]==[d['names'][src],d['names'][dst],q]
 assert cue['arrivalFrame']==i*48+36 and cue['arrivalSample']==cue['arrivalFrame']*2000
paths='story.txt timeline.json driver.py Genesis.z0 Genesis.ptx render.py suite.cjs mux.cjs sound.json Exchange.mov Exchange.wav still-21.jpg still-119.jpg still-207.jpg audit.py'.split()
proof=dict(frames=288,unique_frames=len(set(frames)),fps=24,samples=576000,sample_rate=48000,duration=12,channels=2,pcm_hash=digest(audio),impacts=report['accents'],files={p:digest(read(p)) for p in paths})
print(json.dumps(proof,indent=2))
