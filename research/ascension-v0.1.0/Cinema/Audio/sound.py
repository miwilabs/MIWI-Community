"""Sky Tide / original score and acoustic rendering. No sampled recordings."""
from gesture import *
import wave
from math import tau,sin,cos,sqrt,exp,pi
R=48000;N=12*R
def tone(n):return 440*2**((n-69)/12)
def zeros(n=N):return array.array('f',[0])*n
weights=arr(Path('gesture.miwi').read_bytes())
def gesture(k,t,v):
 if t<=0 or t>=1:return 0.
 a=t*95;i=int(a);u=a-i
 p=192*k+2*i
 return max(0.,(1-u)*(weights[p]+v*weights[p+1])+u*(weights[p+2]+v*weights[p+3]))
def start():
 global ww,events,le,ri
 initialize(Path('.'))
 ww=allocate(W*4);upload(ww,weights.tobytes())
 events=allocate(16*4*2048);le=allocate(N*4);ri=allocate(N*4)
def render(bank):
 for p in (le,ri):zero(p,N*4)
 limits={}
 for row in bank:
  bucket=1<<(int(row[1])-1).bit_length()
  limits.setdefault(bucket,[]).append(row)
 for width,rows in limits.items():
  for j in range(0,len(rows),96):
   group=rows[j:j+96]
   flat=array.array('f',(a for x in group for a in x)).tobytes()
   assert len(flat)==64*len(group)
   upload(events,flat)
   run('modes',width*len(group),events,ww,le,ri,width)
 return [arr(download(addr,N*4)) for addr in (le,ri)]
def add(bank,t,length,k,freq,amp,pan=0,v=.5,phase=0,wobble=0,hz=4.,bend=0,damp=0,ratio=0,index=0,fall=2,offset=0):
 n=round(t*R);size=min(N-n,round(length*R))
 if size<100 or freq>17500:return
 b=pi/4*(1+pan)
 bank.append((n,size,k,v,freq,wobble,hz,phase,bend,damp,amp*cos(b),amp*sin(b),ratio,index,fall,offset))
def strings(bank,rng,at,dur,notes,amp,layers=5):
 for pos,n in enumerate(notes):
  f=tone(n);center=(pos/(len(notes)-1)*2-1)*.48
  for layer in range(layers):
   det=rng.uniform(-9,9)
   base=f*(2**(det/1200))
   vibrato=rng.uniform(4.36,5.8)
   vib=rng.uniform(.0013,.0036)*f/vibrato
   pan=center+rng.uniform(-.37,.37)
   onset=at+rng.uniform(0,.106)
   for j,strength in enumerate([1,.56,.31,.23,.16,.085,.05,.03,.024,.022,.013,.011],1):
    color=strength*(1+.7*exp(-((f*j-1280)/420)**2))
    add(bank,onset,dur*rng.uniform(.96,1.04),1,base*j,color*amp/sqrt(layers),pan,rng.uniform(-.4,.7),rng.uniform(0,tau),vib*j,vibrato,-base*j*.0003,.045*j,offset=rng.uniform(-.34,.34))
def chime(bank,at,n,amp,dur,pan,glass=False):
 f=tone(n)
 ratios=[1,2.001,3.004,4.033,5.08,6.13,7.22,8.31] if not glass else [1,2.006,2.76,4.071,5.405,6.87,8.893,12.34]
 for j,(r,s) in enumerate(zip(ratios,[1,.49,.29,.18,.11,.068,.06,.047])):
  a=amp*s
  add(bank,at,dur,0 if glass else 2,f*r,a,pan,.55,.16*j,.013*j,3.2,.012*j,.38*j,2.02,.042*j,17,.17*j)
  add(bank,at+.003,dur*.92,0 if glass else 2,f*r*1.0016,a*.37,-pan*.9,.17,.32,.03*j,4.7,.015*j,.62*j,offset=.14*j)
def composition():
 s=[];r=random.Random(6281)
 strings(s,r,0,4.26,[43,50,57,62,66],.036,5)
 strings(s,r,2.58,3.90,[45,52,57,62,64,71],.038,5)
 strings(s,r,5.48,4.36,[35,47,54,62,66,73,76],.062,6)
 strings(s,r,8.26,3.65,[38,50,57,61,64,69],.053,5)
 # sparse foreground. Pure acoustic intervals become brighter as the sky opens
 for t,n,a,d,p in [(0.04,50,.127,3.25,-.29),(.45,57,.052,2.3,-.18),(.87,62,.04,2.25,.17),(1.5,78,.118,3.7,.36),(2.625,76,.068,2.22,.22),(3.,74,.098,2.1,.04),(3.38,57,.072,1.4,-.28),(4.43,69,.069,1.85,-.22),(5.2,76,.067,1.72,.28),(6.025,78,.091,2.96,-.17),(8.83,81,.06,1.64,.20),(9.50,76,.055,1.78,.02),(10.5,86,.096,1.49,.26)]:
  chime(s,t,n,a,d,p,t in (1.5,10.5))
 for i,n in enumerate([47,54,59,62,66,71,73,78,83,85,90,95]):
  chime(s,6.08+.184*i-.002*i*i,n,.075*.924**i,1.85,-.72+1.36*i/11)
 for t,n,a in [(2.83,33,.084),(5.94,35,.167),(8.63,38,.115)]:
  for h,p in enumerate([1,.44,.13,.075,.055],1):add(s,t,2.91,3,tone(n)*h,a*p,0,.8,.15*h,.045,1.65,.066*h,h*.25)
 return render(s)
def fx():
 s=[];r=random.Random(170)
 # cloud pressure, passing edge, distant resonances and tiny trapped bubbles
 for h,a in enumerate([1,.54,.22,.15,.065],1):
  add(s,6.,2.37,3,49*h,.21*a,-.07,.9,.13*h,.13,2.15,-7.5*h,1.7*h,1.36,.61,6)
  add(s,5.33,.79,4,69*h,.07*a,.08,.8,.08,.15,3.,-8*h,.23*h)
 for t,amt,d,pan,f in [(1.47,.018,.58,.3,2060),(4.0,.013,.17,.13,1120),(5.48,.018,.38,.14,1800),(10.46,.016,.41,.3,3060)]:
  for k in range(12):add(s,t+r.random()*.037,d,2,f*r.uniform(.96,1.8),amt/(1+k),pan,.83,r.random()*tau,damp=k*.7)
 for i in range(1020):
  t=r.uniform(.12,11.93);dur=r.uniform(.026,.165)
  ac=(.20+.78*exp(-((t-6.62)/.61)**2)+.6*exp(-((t-9.22)/.43)**2))**2
  amp=r.uniform(.0008,.012)*ac
  f=math.exp(r.uniform(math.log(570),math.log(6900)))
  add(s,t,dur,3,f,amp,r.uniform(-.92,.92),r.random(),r.random()*tau,.04,2.,f*r.uniform(.008,.085),4.)
 return render(s)
def wash(stem):
 # Independently excited parallel one-pole filters. Color and level vary with shot timing.
 # Shapes: city breeze, jacket rustle, surf spray, fin wash, gust over water.
 events=[(.18,2.98,4,.6,.14,.15,.4,-.2), (3.27,1.13,7,.2,.047,.12,.14,.14), (3.90,.18,7,.01,.045,.052,.015,.04),(5.08,.67,4,.12,.11,.19,.11,-.51),(5.82,2.85,5,.98,.29,.46,.39,.21),(8.28,.86,4,.38,.13,.25,.26,-.68),(8.89,1.39,5,.52,.15,.33,.36,.71),(9.84,1.95,7,.13,.06,.14,.12,-.32)]
 for ch in range(2):
  noise=random.Random(642+ch);l=stem[ch];a=b=c=d=e=0.
  side=1 if ch else -1
  for j in range(N):
   t=j/R
   x=noise.random()-.5
   a+=.006*(x-a);b+=.043*(x-b);c+=.227*(x-c);d+=.72*(x-d);e+=.001*(x-e)
   if j%32==0:
    low=.105;mid=.026;high=.009;air=.001
    for start,dur,k,x0,x1,x2,x3,pan in events:
     v=(t-start)/dur
     if 0<v<1:
      w=gesture(k,v,.44)*(1+side*pan)
      low+=x0*w;mid+=x1*w;high+=x2*w;air+=x3*w
    mod=1+.15*sin(t*9.37)+.1*sin(t*22.6+ch)+.067*sin(t*45.77)
   l[j]+=mod*((a-e)*low+(b-a)*mid+(c-b)*high*.42+(d-c)*air*.15)
 return stem
def room(stems):
 # parallel comb bank with damped feedback. Cross-taps approximate early reflections.
 left,right=stems
 out=[zeros(),zeros()]
 for i,x in enumerate(stems):
  dry=out[i];other=stems[1-i]
  for p in range(N):dry[p]=x[p]+(.110*other[p-1863] if p>=1863 else 0)+(.063*x[p-3217] if p>=3217 else 0)
  for j,m in enumerate([[1559,2111,2693,3169,3947,4721],[1613,2281,2543,3299,3881,4943]][i]):
   buf=zeros(m);damp=0.;feedback=.81-.019*j
   for p in range(N):
    slot=p%m;damp+=.48*(buf[slot]-damp)
    buf[slot]=x[p]+feedback*damp
    dry[p]+=.074*damp
 return out
def mix(stems):
 out=[zeros(),zeros()]
 for stem,gain in stems:
  for i in range(2):
   a=out[i];b=stem[i]
   for k in range(N):a[k]+=b[k]*gain
 return out
def fade(stem):
 for a in stem:
  for i in range(960):a[i]*=(i/960)**2
  for i in range(23040):a[-1-i]*=sin(pi*.5*i/23040)**2
 return stem
def soft(stem):
 peak=max(max(map(abs,a)) for a in stem)
 x=allocate(N*4);y=allocate(N*4)
 result=[]
 for a in stem:
  upload(x,array.array('f',(v*.986/peak for v in a)).tobytes())
  run('drive',N,x,y);result.append(arr(download(y,N*4)))
 return result
def wav(name,stem,seconds=12):
 count=int(R*seconds)
 buf=array.array('h')
 for a,b in zip(*stem):
  buf.append(round(a*32767));buf.append(round(b*32767))
 data=buf.tobytes()[:4*count]
 with wave.open(name,'wb') as h:
  h.setparams((2,2,R,count,'NONE','not compressed'));h.writeframes(data)
 with wave.open(name,'rb') as h:
  assert h.getnchannels()==2 and h.getframerate()==R and h.getnframes()==count and h.getsampwidth()==2
  v=array.array('h');v.frombytes(h.readframes(count));peak=max(map(abs,v));rms=sqrt(sum(s*s for s in v)/len(v))
  assert peak<32767 and rms>300
 return dict(file=name,rate=R,samples_per_channel=count,channels=2,bits=16,peak_dBFS=20*math.log10(peak/32768),rms_dBFS=20*math.log10(rms/32768),sha256=sha(Path(name).read_bytes()),blocks_rms_dBFS=[round(10*math.log10(max(1e-12,sum(s*s for s in v[i:i+R])/(R*32768**2))),1) for i in range(0,len(v),R)])
def save(stem,base):
 for i,a in enumerate(stem):Path(f'{base}{i}.f32').write_bytes(a.tobytes())
def load(base):
 return [arr(Path(f'{base}{i}.f32').read_bytes()) for i in range(2)]
if __name__=='__main__':
 start()
 music=composition();waves=wash(fx());save(music,'music');save(waves,'waves')
 dry=mix([(music,1.),(waves,.9)])
 pre=wav('SkyTide-Score.wav',soft(fade(music)))
 dryroom=room(dry);save(dryroom,'combined')
 movie=wav('SkyTide-06.wav',soft(fade(dryroom)))
 Path('06-sound.json').write_text(json.dumps(dict(iteration=6,style='Original modal orchestral miniature, asynchronous string modes, struck glass, surf and wind',model=sha(Path('gesture.miwi').read_bytes()),timeline=[1.5,4.,5.5,6.,9.,10.5],score=pre,master=movie),indent=2))
 print(movie)

