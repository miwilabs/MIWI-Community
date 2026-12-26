function koi(t){
 let p=(t-6)/4,px=1480-1610*p,py=514-310*sin(min(1,p)*PI*.84)
 let scale=.9+.23*sin(p*4.1),tilt=.46*cos(2.91*p)
 if(t>=10){px=810-(t-10)*165;py=228-21*sin((t-10)*1.9);scale=.54-.086*(t-10);tilt=.04}
 tr=(x,y)=>{
   let a=(x+250)/870,off=62*a*a*sin(3.95*t-6*a)+9*sin(t*2.7)
   return [px+scale*(cos(tilt)*x-sin(tilt)*(y+off)),py+scale*(cos(tilt)*(y+off)+sin(tilt)*x)]
 }
 // Trailing caudal fins.
 for(let side of [-1,1])for(let j=0;j<18;j++){
  let y=side*(j*9+15),end=592+5*j+38*cos(j*.41)
  path('M290 0 Q439 '+(y*.18)+' '+end+' '+y+' Q458 '+(y*.68)+' 325 '+(side*30),j%5?'ffe4ad39':'f9fbff8c','fff4c3b0',1)
 }
 path('M-100 -84 Q7 -222 278 -42 Q144 -82 50 -44','d5fffcc8','fffbd2',4)
 for(let i=0;i<15;i++)stroke([[-94+i*15,-86],[7+i*12,-141+1.8*i]],2,'fffbd173')
 path('M-297 -8 C-207 -149 10 -149 196 -75 C264 -51 292 -42 369 -27 L370 30 Q295 35 209 69 C23 141 -211 127 -296 28 Q-308 12 -297 -8','dfd6ff','fffdd9',5)
 path('M-297 -8 Q-212 -135 -49 -112 Q117 -108 314 -31 Q122 -54 -40 -19 Q-189 -47 -297 9','ff9758')
 path('M-290 17 C-122 86 74 93 247 43 Q76 139 -141 95 Q-238 74 -290 17','fffddb')
 path('M-73 -87 Q84 -121 221 -43 L139 1 L85 -14 L34 6 L-26 -3','de5143')
 path('M99 22 Q159 1 214 -32 L238 -34 Q278 -25 323 -6 Q180 29 99 22','ff7858')
 path('M-263 -25 Q-196 -103 -92 -86 L-145 -60 L-147 -27 L-218 -16','ee5147')
 path('M-135 -68 C-67 -4 -116 76 -172 65 C-128 54 -84 -10 -135 -68','b65a57')
 dot(-210,-18,27,23,'ffdc87');dot(-210,-18,21,19,'511c3a');dot(-212,-20,14,13,'151943');dot(-221,-28,7,6,'ffffff')
 path('M-301 15 Q-266 3 -238 19 Q-267 10 -301 19','bd5b54')
 for(let i=0;i<16;i++){
  let x=-80+i*27,r=93-64*(i/16)**2
  for(let j=-3;j<=3;j++){
   const y=r*j/3.6,sz=r*.176,c=hash(7*i+j+4)
   let xx=x+(j%2)*11
   path('M'+xx+' '+(y-sz)+' Q'+(xx+36)+' '+y+' '+xx+' '+(y+sz),c>.6?'fffcdb36':'ff92551e',j<0?'fff0bca8':'fc8c696c',1.85)
  }
 }
 for(let i=0;i<10;i++){
  const X=94+5*i,v=145-8*i+27*cos(t*4)
  path('M-102 32 Q-88 144 '+X+' '+v+' Q-36 80 -66 30',i%3?'fffbcf39':'faf1c945','fffbc08c',1.2)
 }
 for(let j of [-1,1]){
  let v=127*j+36*sin(t*3+j)
  path('M-289 14 C-222 '+v+' -113 '+(1.82*v)+' 105 '+v,null,'fff2b5',3.3)
  path('M-290 25 C-236 '+v+' -28 '+(v*1.29)+' 74 '+(v*.81),null,'ffae78',1.9)
 }
 for(let j=0;j<83;j++){
  let x=(1357*hash(j+39)+173*t)%1300-104,y=281*hash(j+154)-123+34*sin(t*2+hash(j)*12)
  let size=1+4*hash(j*9+11)
  dot(x,y,size,size*.73,j%3?'ffe0a79c':'fff6c3eb',0,9)
 }
}
function draw(i){
 let t=i/24;pixels.fill(0)
 if(t<3)pier(t,false)
 else if(t<6)face(t)
 else {koi(t);if(t>=10)pier(t,true)}
 lanterns(t)
 if(aa===1)raw.set(pixels)
 else for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  let o=4*(x+w*y),j=8*(x+W*y)
  for(let k=0;k<4;k++)raw[o+k]=(pixels[j+k]+pixels[j+k+4]+pixels[j+W*4+k]+pixels[j+W*4+k+4]+2)>>2
 }
 fs.writeSync(1,raw)
}
for(let i of process.argv.slice(4))draw(Number(i))
