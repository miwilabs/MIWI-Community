'use strict'
const fs=require('fs'), {sin,cos,PI,sqrt,abs,exp,floor,min,max}=Math
const w=Number(process.argv[2]), h=w*9/16, aa=Number(process.argv[3]),W=w*aa,H=h*aa,F=W/1280
const pixels=new Uint8ClampedArray(W*H*4),raw=Buffer.alloc(w*h*4)
const hash=x=>(Math.imul((x*236333)^0xab02,563863)>>>0)/4294967296
const rgb=s=>[parseInt(s.slice(0,2),16),parseInt(s.slice(2,4),16),parseInt(s.slice(4,6),16),s.length>6?parseInt(s.slice(6,8),16)/255:1]
let tr=(x,y)=>[x,y],oX=0,oY=0,brushCache={}
const col=s=>typeof s==='string'?brushCache[s]??(brushCache[s]=rgb(s)):s
function paint(pts,c){
 const p=pts.map(([x,y])=>{let [u,v]=tr(x,y);return [u*F,v*F]})
 let low=H,high=0
 for(let xy of p){low=min(low,xy[1]);high=max(high,xy[1])}
 low=max(0,Math.ceil(low-.5));high=min(H,Math.ceil(high-.5));if(high<=low)return
 const rows=Array.from({length:high-low},()=>[])
 for(let k=0;k<p.length;k++){
  let [x0,y0]=p[k],[x1,y1]=p[(k+1)%p.length]
  if(y0>y1){let z=y1;y1=y0;y0=z;z=x1;x1=x0;x0=z}
  if(y1===y0)continue
  let xstep=(x1-x0)/(y1-y0),start=max(low,Math.ceil(y0-.5)),end=min(high,Math.ceil(y1-.5))
  for(let y=start;y<end;y++)rows[y-low].push(x0+(y+.5-y0)*xstep)
 }
 const color=col(c)
 for(let y=low;y<high;y++){
  const cuts=rows[y-low].sort((a,b)=>a-b)
  let [r,g,b,a]=typeof color==='function'?color(y/F):color
  const re=r*a,ge=g*a,be=b*a,ae=255*a,inv=1-a
  for(let k=0;k<cuts.length;k+=2){
    let i=4*(W*y+max(0,Math.ceil(cuts[k]-.5))),end=4*(W*y+min(W,Math.ceil(cuts[k+1]-.5)))
    for(;i<end;i+=4){pixels[i]=re+pixels[i]*inv;pixels[i+1]=ge+pixels[i+1]*inv;pixels[i+2]=be+pixels[i+2]*inv;pixels[i+3]=ae+pixels[i+3]*inv}
  }
 }
}
const ramp=(a,b,c,d)=>{let lo=col(c),hi=col(d);return y=>lo.map((v,i)=>v+(hi[i]-v)*min(1,max(0,(y-a)/(b-a))))}
const dot=(x,y,a,b,c,theta=0,n=30)=>paint(Array.from({length:n},(_,i)=>{let u=a*cos(i*2*PI/n),v=b*sin(i*2*PI/n);return [x+u*cos(theta)-v*sin(theta),y+v*cos(theta)+u*sin(theta)]}),c)
const box=(x,y,a,b,c)=>paint([[x,y],[x+a,y],[x+a,y+b],[x,y+b]],c)
const stroke=(pts,w,c)=>{for(let i=1;i<pts.length;i++){let [x,y]=pts[i-1],[u,v]=pts[i],a=v-y,b=x-u,d=w*.5/sqrt(a*a+b*b+.00001);a*=d;b*=d;paint([[x+a,y+b],[u+a,v+b],[u-a,v-b],[x-a,y-b]],c)}}
function path(s,c,pen=null,width=1.8){
 const arr=s.match(/[MLQC]|-?[\d.]+/g);let i=0,pts=[],x=0,y=0
 while(i<arr.length){
  const cmd=arr[i++],a=Number(arr[i++]),b=Number(arr[i++])
  if(cmd==='M'||cmd==='L'){pts.push([a,b]);x=a;y=b;continue}
  let u=+arr[i++],v=+arr[i++],m=cmd==='Q'?u:+arr[i++],n=cmd==='Q'?v:+arr[i++]
  for(let j=1;j<=18;j++){
   let t=j/18,r=1-t
   pts.push(cmd==='Q'?[r*r*x+2*t*r*a+t*t*u,r*r*y+2*t*r*b+t*t*v]:[r*r*r*x+3*t*r*r*a+3*t*t*r*u+t*t*t*m,r*r*r*y+3*t*r*r*b+3*t*t*r*v+t*t*t*n])
  }
  x=m;y=n
 }
 if(c)paint(pts,c);if(pen)stroke(pts,width,pen)
}
function pier(t,near){
 const zoom=near?1.25:1,shift=near?90*(t-10):t*65
 tr=(x,y)=>[640+(x-640)*zoom-shift,540+(y-540)*zoom]
 const night='10132a'
 for(let k=-1;k<7;k++){
  let x=k*331+40
  box(x-4,522,12,208,night);box(x-8,519,20,7,'241731');box(x-8,519,20,1.6,'ec9766')
  for(let a=0;a<4;a++)box(x-4,538+a*4,12,2,'5a3e4b')
 }
 for(let j=0;j<3;j++){box(-100,548+j*53,2100,4,night);box(-100,548+j*53,2100,1,'d3906a')}
 box(-200,681,2400,100,'10132a');box(-200,681,2400,2,'ca6a4c')
 for(let k=0;k<44;k++)stroke([[k*46,683],[k*46-30,726]],1.6,'2d2634')
 for(let k=0;k<13;k++){
  let x=1560-k*17,y=682
  path('M'+x+' '+y+' Q'+(x-10)+' '+(y-100)+' '+(x+35*sin(k+t))+' '+(y-157-k*2)+' Q'+(x+9)+' '+(y-54)+' '+(x+4)+' '+y,night)
 }
 // Back view, brass hair ornament, swept bob, flared flight jacket.
 const px=388,py=519
 tr=(x,y)=>[px+(x-px)*zoom-shift,py+(y-py)*zoom]
 path('M366 509 L408 509 L413 552 L367 548','763947')
 path('M350 535 Q376 526 415 529 L430 543 L469 571 L480 704 L310 710 L318 576 L352 551','141a32','100e26',3)
 path('M332 571 L362 554 L415 550 L445 560 L462 581 L432 573 L415 566 L370 566 L354 580 L345 638 L325 662','273054')
 path('M350 535 Q388 512 424 532 L427 553 L373 556 L349 549','252544','100e26')
 path('M352 538 Q382 523 422 533 L418 537 L380 534','eb9165')
 path('M446 561 L463 568 L474 584 L477 638 L469 592','fcad69')
 path('M368 612 Q383 607 392 591 Q400 604 415 605 L396 616 L392 628 L384 616','c88750')
 path('M374 611 L392 604 L404 607 L392 615','202242')
 path('M357 512 C317 436 369 408 416 433 Q449 454 425 495 L413 511 L398 505 L374 519','12162a')
 path('M353 462 Q366 413 416 434 Q441 449 435 483 Q425 446 401 442 L391 440 L376 442','ffb45e')
 for(let k=0;k<8;k++){
  let x=374+k*6,y=459+6*k,sw=sin(t*4+k*.9)*15
  path('M'+x+' '+y+' Q'+(x-40)+' '+(y+7)+' '+(x-66-k*5)+' '+(y-12+sw)+' Q'+(x-40)+' '+(y+21)+' '+(x+5)+' '+(y+18),k===0?'a24d53':'15182d')
 }
 dot(422,495,3,6,'ffdd8d')
}
function lanterns(t){
 tr=(x,y)=>[x,y]
 for(let i=0;i<78;i++){
  let a=(hash(i*153+21)+.04)**2,d=1+a*6,x=(hash(i*107+912)*1700+t*(14+d*3))%1700-210,y=(hash(i*111+47)*850-t*(6+d*2)+850)%850-38
  if(y>590)continue
  dot(x,y,d*1.9,d*2.1,'ffac5920',.27,10)
  dot(x,y,d*.51,d*.74,'ff9747',.27,8)
  dot(x-d*.11,y+d*.27,d*.36,d*.31,'ffedbe',.27,8)
 }
}
function face(t){
 const turn=1/(1+exp(-12*(t-5.45))),z=1.04+.035*(t-3)-.11*turn
 let dx=-60+14*(t-3)+155*turn,dy=12*sin(t*1.4)-50*turn
 tr=(x,y)=>[dx+645+(x-645)*z,dy+345+(y-345)*z+(x-600)*turn*.1]
 const ink='281632',black='15132b',skin=ramp(127,654,'f5ac8e','ffc6a3')
 // Receding hair, collar and neck.
 path('M212 25 Q413 -218 733 -63 Q994 -36 887 269 L895 512 L829 492 L811 624 L648 597 L321 606 L296 478 L272 526','17162d')
 path('M392 390 L664 521 L690 742 L366 782 L356 567','a55255',ink,4)
 path('M488 431 L632 512 L681 674 L493 565 L430 642','71324a')
 path('M100 794 Q152 671 374 618 L418 562 L456 544 L554 575 L731 740 L796 842','181a34',black,6)
 path('M359 606 L435 544 L555 582 L650 686 L427 616 L310 749','393c69','161735',5)
 path('M419 542 Q491 557 551 572 L604 630 Q519 568 419 550','ffa963')
 path('M586 598 L666 694 L655 641 L712 675 L743 781','13152b','26162d',5)
 path('M384 671 L507 672 L604 714 L603 725 L493 692 L391 700','c87d4c')
 // Profile with lifted chin and nose in warm rim light.
 path('M379 242 Q351 68 555 12 C751 -62 930 44 885 228 L875 277 Q865 315 909 366 L931 385 Q935 392 920 397 L886 408 L884 447 Q897 452 891 462 L883 473 L888 482 Q892 487 881 496 L873 515 Q865 585 822 583 L685 562 C609 546 539 516 492 470 L413 407',skin,ink,3.8)
 path('M489 170 Q511 255 593 312 L582 262 L654 314 L621 196 L768 205 L750 168 L852 206 L887 166 L905 109 L685 17 L487 111','e18a74')
 path('M441 294 Q483 322 553 412 Q551 488 683 550 Q604 543 512 471','dd7867')
 path('M865 161 Q883 276 857 284 L885 358 L919 388 L932 388 Q880 332 878 299 L893 206','ffedb9')
 path('M899 398 L872 398 L898 381','df7e64')
 path('M871 441 L857 451 L883 467 L892 457','df725d')
 path('M844 458 Q863 449 891 457',null,'77304a',3.4)
 path('M876 470 Q865 465 855 469 L872 478','fff0bf')
 path('M877 497 L861 522 Q856 574 806 580 L838 584 Q876 577 877 497','ffebaa')
 const blink=1-exp(-(((t-4.0)/.053)**2))
 // Eye foreshortened toward camera; cornea catches a koi-shaped reflection.
 const base=tr
 tr=(x,y)=>base(x,314+(y-314)*blink)
 path('M630 253 Q705 178 814 244 L821 292 Q769 358 685 327 L646 298','fff1dc')
 path('M632 256 Q689 174 810 236 L819 269 L766 246 Q683 229 647 298','d6a5a3')
 const ex=766+20*turn,ey=273-11*turn
 dot(ex,ey,46,61,ink)
 dot(ex+1,ey+1,41,56,ramp(219,327,'8b3243','ffc351'))
 dot(ex+3,ey+7,29,43,'f28038');dot(ex+6,ey-4,18,42,'33192d')
 path('M736 298 Q768 329 798 286 Q789 336 756 326','ffdf58')
 dot(ex+15,ey-31,15,11,'fffbe7',-.31)
 dot(ex-19,ey+18,8,6,'fff0b2');dot(ex-10,ey+31,3,4,'fffdcf')
 path('M748 254 L767 268 L787 272 L778 273 L753 265 L743 272','fff4d29e')
 path('M662 315 Q706 345 769 328 L718 342 Q681 336 662 315','87364a')
 path('M601 232 L639 244 L609 212 L649 233 Q720 172 818 238 C724 201 679 233 644 292 L633 278 L627 287 L627 267','231331')
 path('M645 221 L615 192 Q623 221 652 235 M631 230 L600 224 L636 246','281533')
 tr=base
 if(blink<.35)path('M599 305 L669 311 Q751 330 810 301 Q748 340 650 322','2b172f')
 path('M629 167 Q688 131 792 174 Q708 150 622 183','4f273e')
 path('M654 360 L669 374 M680 357 L693 371',null,'db7565',2)
 for(let i=0;i<6;i++)stroke([[705+i*12,357],[711+i*12,366]],1.5,'d77664')
 // Wind-driven indigo bob. Strands share roots but have independent tips.
 for(let j=0;j<19;j++){
  let yy=133+j*18,ex=66-41*sin(j*2)+20*j%36,ey=yy+80*sin(t*3.2+j*.6)
  path('M421 '+yy+' Q229 '+(yy+94)+' '+ex+' '+ey+' Q248 '+(yy+142)+' 434 '+(yy+89),j%3?'181833':'34284c')
 }
 path('M490 49 Q434 182 519 486 Q457 432 403 316 Q430 436 479 558 L441 523 L426 556 L377 471 L369 523 C261 388 204 11 461 -85 Q752 -264 923 65 Q950 109 939 250 L865 112 L894 201 L815 104 L852 221 L707 119 L759 187 Q603 132 585 44 Q561 230 616 337 Q556 318 490 49',ramp(0,486,'343560','19182e'),ink,4.2)
 path('M284 167 Q382 -170 758 -72 Q537 -21 420 133 L443 66 L385 144 L413 64','48456e')
 path('M340 36 L291 144 L382 87 L354 127 L437 63 L429 93 L524 41 L478 36 L528 -1 L429 33 L442 3','686080')
 path('M529 27 Q594 231 566 359 Q537 303 523 199 L530 277 L485 157 L457 303 L433 60','29264e')
 path('M600 37 Q744 131 876 139 L752 100 L798 112 L647 -3','4e3659')
 path('M673 -8 Q880 34 936 191 Q939 79 867 21 L830 -4','f78354')
 path('M717 -8 Q865 3 914 84 L869 18 L841 -15','ffdb8b')
 for(let k=0;k<12;k++){
  let sx=428+16*k,xx=sx-100+112*sin(t*2.7+k*.37),yy=282+118*cos(k*3.8)
  path('M'+sx+' -10 Q'+(sx+50)+' 132 '+xx+' '+yy+' Q'+(sx+41)+' 151 '+(sx-26)+' -12',k%3?'231c39':'402e51')
 }
 path('M472 340 C427 262 401 337 437 391 Q459 441 495 430','db7569',ink,3.3)
 path('M459 404 Q417 334 457 347 L478 378 Q437 338 469 403','a24452')
 dot(474,416,9,10,'ffe49c')
 let sway=sin(5*t)*.25-.2
 tr=(x,y)=>base(474+(x-474)*cos(sway)-(y-416)*sin(sway),416+(x-474)*sin(sway)+(y-416)*cos(sway))
 stroke([[474,413],[474,479]],3,'ffe48e')
 path('M483 462 C438 492 466 536 504 519 C466 566 420 481 483 462','ffc658','683043',2.4)
 path('M472 468 Q432 503 484 534 Q439 519 472 468','fff0a3')
 dot(478,499,5,9,'85ffeb')
 tr=(x,y)=>[x,y]
}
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
