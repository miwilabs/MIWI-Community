'use strict'
// Oscillator and mixing primitives adapted from our Loop3 Film/score.cjs. Original Exchange cue. Internally all time positions are in seconds.
// The contact track is independent of tempo or audio scheduling.
const fs=require('fs'),crypto=require('crypto'),assert=require('assert')
const modes=['orbital dub']
function mix(seed,mode=0,film=true){
 if(!modes[mode]||!Number.isSafeInteger(seed)||seed<0||seed>999)throw Error('bad request')
 const sr=48000,n=12*sr,dt=1/sr,tau=2*Math.PI
 let state=(seed+19)*31777
 const random=()=>((state=(Math.imul(1664525,state)+1013904223)>>>0)/4294967296)
 const noise=()=>random()*2-1
 const track=()=>Array.from({length:2},()=>new Float32Array(n))
 const music=track(),sfx=track()
 const freq=i=>440*2**((i-69)/12)
 const ease=x=>Math.min(1,Math.max(x,0))
 const sound=(t,d,pan,volume,fn,dst=music)=>{
  const p=Math.round(t*sr),L=volume*Math.sqrt(.5-pan*.5),R=volume*Math.sqrt(.5+pan*.5),end=Math.min(n-p,Math.ceil(sr*d))
  for(let j=0;j<end;j++){let v=fn(j*dt)*ease((end-j)/162);if(j+p>=0){dst[0][j+p]+=v*L;dst[1][j+p]+=v*R}}
 }
 const notes=[[33,52,55,59,60],[36,52,55,59,62],[31,50,55,57,59],[38,53,57,60,64],[29,52,55,57,60],[33,52,55,59,64]]
 const {sin,cos,exp}=Math
 const table=require('./timeline.json'),partials=[72,76,79],accents=[]
 // One chord every two seconds, keyed transients for sender and receiver.
 for(const [bar,[src,dst,count]] of table.events.entries()){
  const at=bar*2,ch=notes[bar]
  for(let i=1;i<5;i++)for(let j of [-1,1]){
   let w=tau*freq(ch[i])*(1+j*.0026),p=random()*.5
   sound(at-.46,4,j*.66,.038,u=>ease(u/.62)*exp(-.63*u)*(
    sin(w*u+p*sin(u*4.7))+.31*sin(2*w*u+.32*sin(3*u))+.081*sin(3*w*u)))
  }
  const bass=tau*freq(ch[0])
  for(let [off,dur] of [[0,1.08],[1.25,.6]]) sound(at+off,dur,0,.18,u=>ease(u/.06)*ease((dur-u)/.21)*(.79+.21*cos(tau*2*u))*(sin(u*bass)+.22*sin(u*bass*2)))
  for(let j=0;j<16;j++){
   const beat=at+.125*j+(j%2?.015:0)
   if(bar>0 && bar<5 && [0,5,10,14].includes(j))sound(beat,.35,0,.27,u=>ease(u/.0015)*exp(-11.2*u)*sin(tau*(49*u+2.17*(1-exp(-56*u)))))
   if(bar>0 && bar<5 && [4,12].includes(j)){
    let last=0
    sound(beat,.25,.05,.117,u=>{const x=noise();last+=.72*(x-last);return exp(-19*u)*(last+sin(1231*u)*.44)})
   }
   if(bar>0 && bar<5 && (j%4===2||j===9||j===15)){
    let a=0
    sound(beat,.13,noise()*.66,.024,u=>{let x=noise(),v=x-a;a=x;return exp(-39*u)*v})
   }
  }
  function glass(t,person,scale,amp){
   let w=tau*freq(partials[person]+scale)
   for(let side of [-1,1])sound(t,1.89,(person-1)*.49+.17*side,amp*.68,u=>
    ease(u/.0036)*exp(-3.8*u)*(sin(w*(1+side*.0016)*u+1.34*exp(-17*u)*sin(2*w*u))+
       .26*sin(w*2.04*u)*exp(-7*u)+.15*sin(w*4.85*u)*exp(-13*u)))
  }
  for(let i=0;i<count;i++)glass(at+.375+i*.084,src,i===1?12:0,.088)
  let filt=0,slow=0
  for(let i=0;i<sr;i++){
   let u=i/sr,t=at+.395+u,p=(src+(dst-src)*u-1)*.81
   let n=noise();filt+=(n-filt)*(.02+.14*u);slow+=(filt-slow)*.014
   let air=(filt-slow)*.18*sin(Math.PI*u)**1.8
   sfx[0][Math.round(t*sr)]+=air*(1-p);sfx[1][Math.round(t*sr)]+=air*(1+p)
  }
  glass(at+1.5,dst,0,.115)
  if(bar===5)glass(at+1.5,1,-12,.07)
  sound(at+1.5,.4,(dst-1)*.44,.16,u=>ease(u/.003)*exp(-11.2*u)*sin(tau*(83*u+.66*(1-exp(-110*u)))))
  accents.push({from:table.names[src],to:table.names[dst],count,arrivalFrame:bar*48+36,arrivalSample:(bar*2+1.5)*sr})
 }
 for(let j=0;j<2;j++){
  const buf=music[j];let tail=0
  for(let i=0;i<n;i++){
   if(i>18000){tail+=.24*(buf[i-18000]-tail);buf[i]+=.22*tail}
   if(i>12321)buf[i]+=.11*music[1-j][i-12321]
  }
 }
 const wave=Buffer.alloc(44+n*4)
 Buffer.from('524946460000000057415645666d7420100000000100020080bb000000ee0200040010006461746100000000','hex').copy(wave)
 wave.writeUInt32LE(n*4+36,4);wave.writeUInt32LE(n*4,40)
 let sum=0,peak=0
 for(let i=0;i<n;i++)for(let j=0;j<2;j++){
  const val=31000*ease(i/1000)*ease((n-i)/14300)*Math.tanh(2.18*(music[j][i]+sfx[j][i]))
  sum+=val*val;peak=Math.max(peak,Math.abs(val));wave.writeInt16LE(Math.round(val),44+4*i+2*j)
 }
 return {wave,report:{duration:n/sr,seed,peakDBFS:20*Math.log10(peak/32768),rmsDBFS:20*Math.log10(Math.sqrt(sum/(2*n))/32768),accents,hash:crypto.createHash('sha256').update(wave).digest('hex')}}
}
const {wave,report}=mix(42)
fs.writeFileSync('Exchange.wav',wave);fs.writeFileSync('sound.json',JSON.stringify(report,null,2))
