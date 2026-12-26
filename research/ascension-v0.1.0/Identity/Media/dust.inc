// Far luminous motes move in three-dimensional depth planes, with lens blur.
let px0=0;
while px0<7 {
 let par=real(px0);
 let span=6.0+par*2.1;
 let gx=20.0+(u+angle*0.93)*span+sin(par+time*0.23)*0.19;
 let gy=20.0+(v-tilt*1.49)*span-time*0.121-par*0.083;
 let cx=integer(gx);let cy=integer(gy);
 let cell=((cx*41771+cy*38479+px0*8249)*1319)&65535;
 let off1=real((cell*877)&65535)/65536.0;
 let off2=real((cell*527)&65535)/65536.0;
 let fx=gx-real(cx)-0.12-0.76*off1;let fy=gy-real(cy)-0.12-0.76*off2;
 let radial=(fx*fx+fy*fy)*0.01+0.0000001;
 let light=exp(-radial*125000.0)*0.082*off1+exp(-radial*13000.0)*0.005;
 if px0==0 {light=light+0.017*sig((0.00011-radial)*110000.0);}
 let falloff=minf(1.0,maxf(0.0,v*4.0+0.61));
 let shine=light*off2*falloff;
 r=r+shine*(0.85+0.93*off2);g=g+shine;b=b+shine*(1.3-off2);
 px0=px0+1;}

