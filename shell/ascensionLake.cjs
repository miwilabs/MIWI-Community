'use strict'
// A procedural landscape study. All geometry is drawn in linear depth order.
// The luma buffer is graded by a palette shared with the Orbit renderer.
const {sin,cos,floor,abs,min,max,exp,sqrt}=Math
const W=480,H=270,B=164
function hash(k){
 k=Math.imul(k^(k>>>16),0x45d9f3b)
 k=Math.imul(k^(k>>>16),0x45d9f3b)
 return ((k^(k>>>16))>>>0)/4294967296
}
function noise(x,s){
 let i=floor(x),f=x-i
 f=f*f*(3-2*f)
 return hash(i+s)*(1-f)+hash(i+s+1)*f
}
function ridge(u,s){
 return 14*noise(u/34,s)+8*noise(u/17,s+14)+4*noise(u/5,s+22)+2*noise(u/2,s+33)
}
function tree(a,x,y,h,v,s){
 const left=max(0,floor(x-h*.28)),right=min(W-1,x+h*.28)
 for(let j=max(0,floor(y-h));j<=min(H-1,y);j++){
  const f=(j-y+h)/h
  const width=f>.93?h*.016:h*(.007+f*(.077+.10*noise((j-y)*.38,s)))
  for(let i=left;i<=right;i++){
   const d=abs(i-x)
   if(d<=width*(.8+.5*hash(s+floor(j-y)*512+floor(d))))a[j*W+i]=v
  }
 }
}
module.exports=function lake(seed,t){
 const a=new Float32Array(W*H),sun=283+seed%60-3*t,sy=86-3*t
 for(let j=0;j<B;j++){
  const sky=99+101*sin(j*.011),cloud=exp(-(((j-61)/43)**2))
  for(let i=0;i<W;i++){
   const d=(i-sun)**2+(j-sy)**2
   const u=i+6*t
   const mist=max(0,noise(j*.53+.52*sin(u*.03),seed)*.55+noise(u*.025+floor(j*.1)*31,seed)*.45-.61)
   a[j*W+i]=d<620?255:sky+48*exp(-d/3900)+cloud*mist*70
  }
 }
 for(let layer=0;layer<4;layer++){
  const s=seed+layer*731,pan=[6,13,24,39][layer]*t
  for(let i=0;i<W;i++){
   const u=i+pan
   const peak=min(1,abs(u-308-layer*8)/222)
   const y=96+layer*18+10*cos(u*.029+layer)-peak*(53-layer*5)+ridge(u,s)
   const top=min(B-1,max(0,floor(y)))
   const light=ridge(u+4,s)-ridge(u-4,s)
   for(let j=top;j<B;j++){
    const z=j-top
    let v=130-29*layer+min(38,.68*z)+min(12,max(-12,light))*max(0,1-z/37)
    if(layer===0&&y<88&&z<min(11,88-y)&&noise((u+.83*z)*.17,s+7)>.53)v+=31
    a[j*W+i]=v
   }
   if(layer===3&&hash(floor(u)+s)>.46)tree(a,i,top+3,4+hash(floor(u)+s+34)*10,42,s+floor(u))
  }
 }
 for(let j=B;j<H;j++){
  const h=j-B,xscale=3+.08*h
  for(let i=0;i<W;i++){
   const wind=noise(i/xscale+t*6,seed+j*911)-.5
   const k=max(0,min(B-1,floor(B-1-h*.92+(1+h*.22)*wind)))
   const offset=min(W-1,max(0,floor(i+wind*6)))
   const glitter=abs(i-sun)<(6+h*.35)*(1+wind)&&wind>.18
   a[j*W+i]=glitter?247:12+.8*a[k*W+offset]+wind*22-h*.19
  }
 }
 // Distant flock, opposing camera motion and the foreground pan.
 for(let n=0;n<6;n++){
  const x=120+66*t-12*n,y=44-abs(2-n)*4+2*sin(5*t+n)
  for(let dx=-4;dx<=4;dx++){
   const k=floor(y-abs(dx)*.50*sin(n*1.7+t*19)+.7*sin(abs(dx)*.8))*W+floor(x+dx)
   a[k]=40
  }
 }
 for(let i=0;i<W;i++){
  const x=i+55*t
  const bank=floor(280-93*max(0,1-x/242)-102*max(0,(x-387)/162)+ridge(x,seed+10)*.64)
  if(bank>=H)continue
  for(let j=bank;j<H;j++)a[j*W+i]=13+noise(j*.34,seed)*4
 }
 for(let n=0;n<65;n++){
  const x=n*9+3*hash(n+seed),right=x>410
  if(x>173&&!right)continue
  const y=right?303-(x-387)*.63:213+x*.39
  const h=(right?(x-410)*.85:180-x)*(.27+.83*hash(n+seed+111))+10
  tree(a,x-55*t,y,h,7+hash(n+seed)*13,seed+n)
 }
 return a
}
