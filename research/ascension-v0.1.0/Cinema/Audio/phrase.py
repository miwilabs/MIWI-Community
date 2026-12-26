"""Controlled speech probe for VOXA. Only the hand-timed phrase 'Hello. I know.'"""
from voices import *
# Time, pitch ratio, voicing, breath, F1, F2, F3 in the lower register
frames=[
(0,.95,0,0,440,1470,2500),
(.084,1.02,0,0,480,1440,2460),
(.125,1.03,0,1.34,560,1450,2500),
(.172,1.10,.5,.71,540,1470,2470),
(.215,1.13,.65,.11,515,1470,2510),
(.263,1.08,.5,.05,460,1330,2540),
(.302,1.04,.37,.036,380,1170,2640),
(.351,1.06,.50,.045,390,1090,2660),
(.433,1.22,.95,.13,540,1050,2490),
(.536,1.26,.9,.134,472,935,2430),
(.624,1.21,.74,.15,422,876,2420),
(.724,1.025,.31,.096,362,757,2350),
(.786,.94,0,.047,311,782,2350),
(.853,.93,0,0,325,769,2360),
(1.03,.96,0,0,569,1197,2400),
(1.069,1.01,.39,.26,705,1230,2450),
(1.128,1.08,.87,.15,745,1240,2580),
(1.173,1.12,.86,.132,713,1380,2550),
(1.231,1.08,.73,.131,542,1690,2570),
(1.281,1.02,.52,.10,412,2020,2590),
(1.31,.98,.33,.08,275,1800,2600),
(1.357,.99,.46,.03,253,1620,2750),
(1.415,1.04,.32,.03,240,1610,2620),
(1.462,1.15,.51,.066,321,1370,2520),
(1.501,1.23,.91,.087,538,1080,2310),
(1.569,1.19,.937,.13,531,975,2370),
(1.645,1.053,.82,.133,446,840,2280),
(1.722,.899,.51,.107,388,810,2320),
(1.786,.81,.18,.156,356,789,2340),
(1.844,.75,0,.062,340,748,2310),
(1.938,.79,0,0,360,750,2320)]
def talk(fem):
 rng=random.Random(404+int(fem))
 n=2*R
 t=0.;p=0.;frame=array.array('f')
 x0=x1=x2=b=0.;k=0
 for j in range(n):
  t=(j/R)*(1.015 if fem else .98)
  if t>frames[k+1][0] and k+2<len(frames):k+=1
  a=frames[k];z=frames[k+1]
  mix=min(1,(t-a[0])/(z[0]-a[0]))
  mix=mix*mix*(3-2*mix)
  pitch,voicing,air,f1,f2,f3=(u+(v-u)*mix for u,v in zip(a[1:],z[1:]))
  b+=.007*(rng.random()-.5-b)
  f=pitch*(195 if fem else 107)*(1+.006*sin(56*t)+.0045*sin(37*t)+.24*b)
  p=(p+tau*f/R)%tau
  size=(1.137 if fem else 1)*(1+.009*sin(t*18.9))
  u=rng.random()-.5
  x0+=.035*(u-x0);x1+=.228*(u-x1);x2+=.52*(u-x2)
  aspir=(x1-x0)*1.28+(x2-x1)*.28
  amp=voicing*(.73+.27*gesture(6,((t-.106)/.74 if t<1 else (t-1.024)/.86),.5))
  nasal=max(0.,min(1.,(t-1.273)/.036,(1.468-t)/.023));hiss=aspir*air*(.84+.52*sin(p)) 
  frame.extend((hiss+nasal*amp*(.61*sin(p)+.29*sin(2*p)),p,amp*(1-.93*nasal),f,f1*size,f2*size,f3*size,3430*size))
 a=allocate(n*32);g=allocate(n*4);upload(a,frame.tobytes())
 run('singing',n,a,g);signal=arr(download(g,n*4))
 return signal
if __name__=='__main__':
 start()
 mono=zeros()
 for i,female in enumerate([True,False]):
  x=talk(female)
  for j,v in enumerate(x):mono[j+round((.04+2.15*i)*R)]=v
 stem=[mono,mono];mixed=[zeros(),zeros()]
 for ch,o in enumerate(mixed):
  for j,v in enumerate(mono):
   o[j]=v
   if j>4627:o[j]+=.045*mono[j-921-100*ch]+.027*mono[j-2367-23*ch]+.021*mono[j-3829-ch*127]
 result=wav('Iris-Cedar-Phrase.wav',soft(mixed),4.38)
 Path('07-phrase.json').write_text(json.dumps(dict(iteration=7,probe=result,phrase='Hello. I know.',voices=['Iris','Cedar'],limits='Manually timed speech gestures. No cloned voice. No general text conversion or human naturalness measurement.'),indent=2))
 print(result)


