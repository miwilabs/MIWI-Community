from sound import *
import sound as studio
from pathlib import Path
from math import pi
# Conditional vocal curves for an original two-register vocalise, inspired by MIWI's prior Iris / Cedar formant layout.
# No recorded speakers. Breath is filtered stochastic air, independent for each take.
def path(keys,x):
 for (pos,u),(end,v) in zip(keys,keys[1:]):
  if x<=end:
   a=min(1,max(0,(x-pos)/(end-pos)))
   return u+(v-u)*a*a*(3-2*a)
 return keys[-1][1]
def sing(target,start,length,fem,keys,amp,pan,seed,aironly=False):
 n=int(length*R);rng=random.Random(seed);p=0.;frame=array.array('f')
 x0=x1=x2=0;prev=0;w2=0
 for j in range(n):
  t=j/R;x=j/n
  f=tone(path(keys,x)+.052*sin(t*7.71)+.022*sin(t*24.85)+.147*min(1,t*2.58)*sin(tau*5.28*t+.45*sin(t*7.4))+.012*rng.uniform(-1.,1.))
  p=(p+tau*f/R)%tau
  shape=gesture(7 if aironly else 6,x,.45)
  a=(rng.random()-.5)
  x0+=.035*(a-x0);x1+=.21*(a-x1);x2+=.57*(a-x2)
  aspiration=(x1-x0)*.75+(x2-x1)*.52
  air=aspiration*(.32+.28*sin(p)+1.22*(1-x)**7+1.37*x**6)
  if aironly:air=aspiration*4.2
  y=path([(0,.1),(.14,.25),(.36,.98),(.55,.83),(.83,.27),(1,.11)],x)
  size=(1.13 if fem else .95)*(1+.012*sin(t*9.15))
  one=(361+416*y)*size;two=(775+484*y+88*sin(t*4.4))*size
  three=(2450+143*y)*size;four=3350*size
  peak=shape*amp*(1+.032*sin(t*16.37)+.027*sin(t*41.32))
  frame.extend([peak*air, p, 0. if aironly else peak,f,one,two,three,four])
 a=allocate(n*32);b=allocate(n*4);upload(a,frame.tobytes())
 run('singing',n,a,b);o=arr(download(b,n*4))
 for ch in range(2):
  spread=int(7*(1+pan)) if ch else 0
  gain=cos(pi/4*(1+pan)) if ch==0 else sin(pi/4*(1+pan))
  i0=round(start*R)+spread
  for j in range(min(n,N-i0)):target[ch][i0+j]+=gain*o[j]
def gesture1(n):
 return [(0,n-1.4),(.17,n),(.35,n+.04),(.418,n+3.07),(.51,n+3),(.612,n+4.91),(.7,n+5.14),(.86,n+4.92),(1,n+3.)]
def gesture2(n):
 return [(0,n+1),(.16,n),(.48,n+.18),(.57,n-2.12),(.75,n-2.0),(1,n-3.21)]
def writeVoice(name,buf):
 # 5 s of close vocal breath and sustained vowel with short reflections.
 return wav(name,soft(room(buf)),5.0)
if __name__=='__main__':
 start()
 examples=[]
 for i,name in enumerate(['Iris-Vocalise.wav','Cedar-Vocalise.wav']):
  scene=[zeros(),zeros()];n0=62-i*12
  sing(scene,.08,.51,i==0,[(0,n0),(1,n0)],.081,0,828+i,True)
  sing(scene,.43,2.26,i==0,gesture1(n0),.26,0,265+i)
  sing(scene,2.52,1.57,i==0,gesture2(n0+2),.206,0,888+i)
  examples.append(writeVoice(name,scene))
 vocal=[zeros(),zeros()]
 sing(vocal,3.63,.61,True,[(0,67),(1,64)],.046,-.16,427,True)
 sing(vocal,5.20,.64,True,[(0,67),(1,64)],.029,-.08,327,True)
 sing(vocal,5.90,3.29,True,[(0,65),(.16,66),(.36,66.02),(.5,69),(.58,68.91),(.74,71),(.94,71),(1,70)],.083,.11,302)
 sing(vocal,6.36,2.69,False,[(0,52),(.15,54),(.42,54.06),(.57,57),(.9,57),(1,56)],.039,-.25,329)
 sing(vocal,8.9,2.44,True,gesture2(69),.068,.02,831)
 score=load('combined')
 layer=room(vocal)
 full=mix([(score,1.),(layer,1.)])
 final=wav('SkyTide.wav',soft(fade(full)))
 audit=dict(iteration=7,kernel_sha=sha(Path('Genesis.z0').read_bytes()),model_sha=sha(Path('gesture.miwi').read_bytes()),voices=examples,master=final,limits='Nonverbal synthetic vowel glides and aspiration. No natural speaker recordings, text to speech, or speaker similarity test.')
 Path('07-voices.json').write_text(json.dumps(audit,indent=2));print(final)

