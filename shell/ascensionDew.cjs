'use strict'
// Local macro study. World coordinates in microlens image units. Deterministic,
// bounded textures, cap normals, refracted thickness and depth-dependent blur.
const {sin,cos,floor,abs,min,max,sqrt,exp,pow}=Math
const W=1800,H=1120,N=W*H
const clamp=x=>min(1,max(0,x))
const hash=x=>{x=Math.imul(x^(x>>>16),0x45d9f3b);x=Math.imul(x^(x>>>16),0x45d9f3b);return (x>>>0)/4294967296}
function n(x,y){
 const i=floor(x),j=floor(y),l=i+j*4097
 let u=x-i,v=y-j;u*=u*(3-2*u);v*=v*(3-2*v)
 return (1-v)*(hash(l)*(1-u)+hash(l+1)*u)+v*(hash(l+4097)*(1-u)+hash(l+4098)*u)
}
function line(x){return 1/(1+x*x)}
function mid(x){return 612-(x-900)*.36-.00012*(x-900)*(x-900)}
function width(x){return 452-.135*(x-900)-.00026*(x-900)*(x-900)}
function scene(seed){
 let sid=seed*123456+11
 function rnd(){return hash(sid++)}
 const img=new Float32Array(N*3),depth=new Float32Array(N),mask=new Uint16Array(N)
 const set=(k,r,g,b)=>{img[k*3]=r;img[k*3+1]=g;img[k*3+2]=b}
 const lights=Array.from({length:110},()=>[rnd()*W,rnd()*H,15+pow(rnd(),2)*133,rnd()**3*.63])
 for(let y=0,k=0;y<H;y++)for(let x=0;x<W;x++,k++){
  const m=mid(x),v=y-m,d=abs(v),l=width(x),a=d/l
  const grain=hash(k+seed)
  depth[k]=y+.18*x
  if(a>1+.012*n(x/11,y/14)){
   depth[k]=-200
   const c=n(x/315,y/248)*.8+.34*n(x/78,y/113),glow=clamp(1-y/670)
   set(k,6+c*70+94*glow,28+c*91+80*glow,30+c*73+62*glow);continue
  }
  const h=n(x/51,y/52),f=n(x/14,y/12),g=n(x/3.2,y/4)
  const u=x-d*(v>0?.82:1.42)-.0012*d*d+9*h+2*f+g
  const minor=abs(((u/19+10)%1)-.5),ridge=abs(((u/136+10)%1)-.5)
  const main=line(d/7),branch=line(ridge*55)*(1-a*.75),small=line(minor*15)
  const cap=abs(sin(d*.49+3*f+2*h+u*.033))
  const fibers=2*g+3*f+2*h+grain-3.7
  const side=v<0?1:.66
  const lum=side*(.7+.27*sin(.011*d+.004*x)+.22*h+.11*f-.25*a)+.04*fibers
  const rim=clamp(1-(l+4-d)/8)
  const vein=.85*main+.64*branch+.23*small+.12*cap+.86*rim
  const warm=n(x/383,y/213)
  set(k,4+lum*(11+warm*67)+100*vein,37+lum*104+72*vein,29+lum*16+18*vein)
 }
 for(const [cx,cy,r,g] of lights){
  for(let y=max(0,floor(cy-r-4));y<min(H,cy+r+4);y++)for(let x=max(0,floor(cx-r-4));x<min(W,cx+r+4);x++){
   const k=y*W+x;if(depth[k]!==-200)continue
   const d=sqrt((x-cx)**2+(y-cy)**2)
   const c=(clamp((r-d)*.22)+.31*line((r-d)/2))*g
   img[k*3]+=216*c;img[k*3+1]+=210*c;img[k*3+2]+=154*c
  }
 }
 const drops=[[1000,458,149],[629,601,65],[1267,334,43],[538,382,42],[1103,788,64],[286,696,118],[1480,553,76]]
 for(let i=0;i<970;i++){
  const x=130+rnd()*1530,y=90+rnd()*940,r=2+rnd()**6*34
  if(abs(y-mid(x))+r>width(x)||drops.some(([cx,cy,s])=>(x-cx)**2+(y-cy)**2<(s+r+4)**2))continue
  drops.push([x,y,r])
 }
 const orig=img.slice()
 for(let b=0;b<drops.length;b++){
  const [cx,cy,r]=drops[b]
  for(let y=max(0,floor(cy-1.3*r));y<min(H,cy+1.65*r);y++)for(let x=max(0,floor(cx-1.4*r));x<min(W,cx+1.6*r);x++){
   const k=y*W+x,dx=(x-cx)/r,dy=(y-cy)/r,z=dx*dx+dy*dy*.99
   if(z<1){mask[k]=b+1;depth[k]=cy+.18*cx-.15*r*sqrt(1-z);continue}
   const a=(dx-.19)**2+(dy-.28)**2
   const c=1-.59*clamp((1.46-a)*1.65)-.19*line((z-1)*9)
   img[k*3]*=c;img[k*3+1]*=c;img[k*3+2]*=c
  }
 }
 for(let k=0;k<N;k++){
  if(!mask[k])continue
  const [cx,cy,r]=drops[mask[k]-1],u=(k%W-cx)/r,v=(floor(k/W)-cy)/r
  const z=sqrt(max(0,1-u*u-v*v*.99)),f=.03+.92*pow(1-z,3.4)
  const s=(1.85*z-1.04)*r
  const j=3*(max(0,min(H-1,floor(cy-v*s))) *W+max(0,min(W-1,floor(cx-u*s))))
  const a=clamp(.50-.5*v)*.37+.44+.18*hash(mask[k]+203)
  const focus=exp(-((u-.23)**2*8+(v-.61)**2*22))
  const edge=clamp((.14-z)*6)
  const light=clamp((-v-.19)*3)*clamp((z-.23)*4)*(.42+.58*n(6*u,9*z))
  const reflected=light*(.25+.85*abs(v))+.12*f
  const caustic=focus*(.64+.36*n(9*u,6*v))+.22*line((z-.35)*19)*clamp(v*2)
  const glint=.18*line(6*(u+.39))*line(12*(v+.51))
  const spec=glint*381+edge*135
  set(k,orig[j]*a*(1-f)+184*caustic+spec+147*reflected,orig[j+1]*a*(1-f)+191*caustic+spec+175*reflected,orig[j+2]*a*(1-f)+61*caustic+spec+193*reflected)
 }
 return {img,depth,drops,mask}
}
let cached
function render(seed,t,w,h,stage=w>=1920?7:1){
 if(!cached||cached.seed!==seed)cached={seed,...scene(seed)}
 const {img,depth,drops,mask}=cached
 const output=new Uint8ClampedArray(3*w*h),tmp=new Float32Array(output.length),radius=new Float32Array(w*h)
 const zoom=(1.13-.26*t)*1280/w,focus=717-115*t
 for(let y=0,k=0;y<h;y++)for(let x=0;x<w;x++,k++){
  const X=859+t*117+(x-w/2)*zoom,Y=535-49*t+(w>=1920?4*sin(t*6.283+X*.004):0)+(y-h/2)*zoom
  const i=floor(X),j=floor(Y),u=X-i,v=Y-j,b=i+j*W
  const depthValue=depth[b]
  const r=radius[k]=(depthValue<0?2.1:min(15,max(0,abs(depthValue-focus)-25)*.037))/zoom
  const sunlight=w>=1920?(.91+.19*line(4*(x/w+.36*y/h-1.35*t))):1
  const vig=sunlight*(1-.26*((x/w-.5)**2+(y/h-.5)**2))
  let shine=0
  if(mask[b]){
   const [cx,cy,size]=drops[mask[b]-1]
   const dx=(X-cx)/size+.45-.2*t+.19*hash(mask[b]*1973),dy=(Y-cy)/size+.48+.17*hash(mask[b]*191)
   shine=(.69+.55*hash(mask[b]*173))*(line(dx*dx*238+dy*dy*380)*274+line((dx-.19)**2*940+(dy+.06)**2*291)*156+line(dx*dx*7+dy*dy*60)*66)
  }
  for(let ch=0;ch<3;ch++){
   const m=b*3+ch
   tmp[k*3+ch]=vig*((1-v)*((1-u)*img[m]+u*img[m+3])+v*((1-u)*img[m+3*W]+u*img[m+3*W+3]))+shine
  }
 }
 const row=new Float64Array(3*(w+1))
 for(let pass=0;pass<4;pass++){
  const vertical=pass%2,count=vertical?w:h,length=vertical?h:w,step=vertical?w:1
  for(let l=0;l<count;l++){
   const start=vertical?l:l*w
   for(let i=0,j=start;i<length;i++,j+=step)for(let c=0;c<3;c++)row[3*i+c+3]=row[3*i+c]+tmp[3*j+c]
   for(let i=0,j=start;i<length;i++,j+=step){
    const r=radius[j],d=floor(r),f=r-d
    const lo=max(0,i-d),hi=min(length,i+d+1),a=max(0,lo-1),b=min(length,hi+1)
    for(let c=0;c<3;c++){
     const q=(1-f)*(row[3*hi+c]-row[3*lo+c])/(hi-lo)+f*(row[3*b+c]-row[3*a+c])/(b-a)
     if(pass===3)output[j*3+c]=q+(hash(j)-.5)*3
     else tmp[j*3+c]=q
    }
   }
  }
 }
 if(stage>=2){
  const colors=[[4,3,5],[24,23,27],[39,40,45],[54,56,61],[69,72,77],[85,88,96],[98,105,117],[113,120,135],[131,135,149],[156,149,158],[179,163,166],[200,179,177],[218,194,184],[225,213,194],[224,238,211],[241,246,233]]
  const mix=stage>=3?.32:.19
  for(let y=0,k=0;y<h;y++)for(let x=0;x<w;x++,k+=3){
   const l=.299*output[k]+.587*output[k+1]+.114*output[k+2]
   const f=min(15,max(0,(l-8)/16)),lo=floor(f),hi=min(15,lo+1)
   const glow=stage>=4?max(0,1-x/w-y/h*.73)*(.62+.38*cos(6*t)):0
   for(let ch=0;ch<3;ch++){
    const ref=colors[lo][ch]+(f-lo)*(colors[hi][ch]-colors[lo][ch])
    const v=output[k+ch]*(1-mix)+ref*mix
    output[k+ch]=v+(stage>=3?.09*(v-116):0)+glow*(ch===0?44:ch===1?29:11)
   }
  }
 }
 if(stage>=5)for(let j=0;j<32;j++){
  const p=hash(j*53+seed),px=w*(hash(j+981)+.07*t+.013*sin(5*t+p*41)),py=h*(hash(j*97+seed)-.095*t)
  const rad=max(1,(.001+.005*p)*w),power=(.32+.28*sin(j+t*6))*(stage>=6?1:.56)
  for(let y=max(0,floor(py-rad));y<min(h,py+rad);y++)for(let x=max(0,floor(px-rad));x<min(w,px+rad);x++){
   const v=max(0,1-((x-px)**2+(y-py)**2)/(rad*rad))*power
   for(let c=0;c<3;c++){const idx=3*(y*w+x)+c;output[idx]+=(245-36*c-output[idx])*v}
  }
 }
 return output

}
module.exports=render

