// MIWI baseline 4:2:0 MJPEG + stereo signed PCM in a QuickTime container.
// DCT, Huffman coding, atom layout and interleaving are written here.
'use strict'
const fs=require('fs'),assert=require('assert')
const [W,H]=process.argv.slice(2).map(Number)
assert(W%16===0&&H%16===0)
const concat=(...a)=>Buffer.concat(a), str=s=>Buffer.from(s,'ascii'),byte=(...b)=>Buffer.from(b),empty=n=>Buffer.alloc(n)
const u16=(...v)=>Buffer.from(v.flatMap(n=>[(n>>8)&255,n&255]))
const u32=(...v)=>Buffer.from(v.flatMap(n=>[(n>>>24)&255,(n>>16)&255,(n>>8)&255,n&255]))
const seg=(id,b)=>concat(byte(255,id),u16(b.length+2),b)
const zig=[0,1,8,16,9,2,3,10,17,24,32,25,18,11,4,5,12,19,26,33,40,48,41,34,27,20,13,6,7,14,21,28,35,42,49,56,57,50,43,36,29,22,15,23,30,37,44,51,58,59,52,45,38,31,39,46,53,60,61,54,47,55,62,63]
const q=Array.from({length:64},(_,i)=>Math.round(2.4+.29*((i>>3)**2+(i&7)**2)))
const dc=Array.from({length:12},(_,i)=>i)
const ac=[0,1,2,3,4,0x11,5,0x21,0x12,6,0x31,0x41,0x22,0xf0]
for(let z=0;z<16;z++)for(let v=1;v<=10;v++)if(!ac.includes(z*16+v))ac.push(z*16+v)
const dl=[0,1,3,2,6],al=[0,1,2,3,4,4,0,0,0,0,148]
const table=(keys,lens)=>{
 let s=0,k=0,out=[]
 for(let j=0;j<lens.length;j++){
  s*=2
  for(let t=0;t<lens[j];t++)out[keys[k++]]=[s++,j+1]
  assert(s<(2**(j+1)))
 }
 assert(k===keys.length)
 return out
}
const dh=table(dc,dl),ah=table(ac,al)
const head=concat(byte(255,216),seg(224,concat(str("JFIF\0"),byte(1,1,0),u16(1,1),byte(0,0))),
 seg(219,byte(0,...zig.map(i=>q[i]))),
 seg(192,concat(byte(8),u16(H,W),byte(3,1,34,0,2,17,0,3,17,0))),
 seg(196,byte(0,...dl,...empty(16-dl.length),...dc,16,...al,...empty(16-al.length),...ac)),
 seg(218,byte(3,1,0,2,0,3,0,0,63,0)))
const work=new Float32Array(64),dst=new Int32Array(64),c=new Float32Array(64),buf=Buffer.alloc(W*H*4)
for(let i=0;i<64;i++)c[i]=Math.cos((i>>3)*(2*(i&7)+1)*Math.PI/16)*(i<8?Math.SQRT1_2:1)*.5
let val=0,bits=0,pos=0
function push(code,n){
 val=(val<<n)|code;bits+=n
 while(bits>=8){
  bits-=8;let v=val>>>bits&255;buf[pos++]=v;if(v===255)buf[pos++]=0
 }
}
function block(input,prev){
 for(let y=0;y<64;y+=8)for(let x=0;x<8;x++){
  let s=0;for(let j=0;j<8;j++)s+=input[y+j]*c[x*8+j]
  work[y+x]=s
 }
 for(let x=0;x<8;x++)for(let y=0;y<64;y+=8){
  let s=0;for(let j=0;j<8;j++)s+=work[x+j*8]*c[y+j]
  dst[y+x]=Math.round(s/q[y+x])
 }
 let vv=dst[0]-prev,sz=32-Math.clz32(Math.abs(vv)),dcCode=dh[sz]
 push(dcCode[0],dcCode[1]);if(sz)push(vv<0?(1<<sz)-1+vv:vv,sz)
 let z=0
 for(let i=1;i<64;i++){
  const v=dst[zig[i]];if(!v){z++;continue}
  while(z>=16){push(ah[240][0],ah[240][1]);z-=16}
  const n=32-Math.clz32(Math.abs(v)),k=ah[z*16+n];push(k[0],k[1]);push(v<0?(1<<n)-1+v:v,n);z=0
 }
 if(z)push(ah[0][0],ah[0][1])
 return dst[0]
}
const Y=new Float32Array(64),U=new Float32Array(64),V=new Float32Array(64)
function jpeg(frame){
 pos=bits=val=0
 let y0=0,u0=0,v0=0
 for(let yy=0;yy<H;yy+=16)for(let xx=0;xx<W;xx+=16){
  U.fill(0);V.fill(0)
  for(let by=0;by<=8;by+=8)for(let bx=0;bx<=8;bx+=8){
   for(let y=0;y<8;y++)for(let x=0;x<8;x++){
    let pixel=frame[(yy+y+by)*W+xx+x+bx]|0
    const r=pixel>>16,g=pixel>>8&255,b=pixel&255,l=.299*r+.587*g+.114*b
    const i=((y+by)>>1)*8+((x+bx)>>1)
    Y[y*8+x]=l-128;U[i]+=(b-l)*.14108;V[i]+=(r-l)*.178316
   }
   y0=block(Y,y0)
  }
  u0=block(U,u0);v0=block(V,v0)
 }
 if(bits)push((1<<(8-bits))-1,8-bits)
 return concat(head,buf.subarray(0,pos),byte(255,217))
}
const atom=(kind,...parts)=>concat(u32(8+parts.reduce((a,v)=>a+v.length,0)),str(kind),...parts)
const box=(kind,...parts)=>atom(kind,u32(0),...parts)
const matrix=u32(65536,0,0,0,65536,0,0,0,1<<30),len=576000
const sizes=[],video=[],audio=[]
function track(pic){
 const desc=pic?atom('jpeg',empty(6),u16(1),empty(4),str('MIWI'),u32(0,512),u16(W,H),u32(72<<16,72<<16,0),u16(1),byte(4),str('MIWI'),empty(27),u16(24,65535)):atom('sowt',empty(6),u16(1),empty(8),u16(2,16,0,0),u32(48000<<16))
 const stbl=atom('stbl',box('stsd',u32(1),desc),box('stts',u32(1,pic?288:len,pic?2000:1)),
  box('stsc',u32(1,1,pic?1:2000,1)),box('stsz',pic?u32(0,288,...sizes):u32(4,len)),box('stco',u32(288,...(pic?video:audio))))
 const minf=atom('minf',pic?atom('vmhd',u32(1),empty(8)):box('smhd',empty(4)),atom('dinf',box('dref',u32(1),atom('url ',u32(1)))),stbl)
 const mdia=atom('mdia',box('mdhd',u32(0,0,48000,len),u16(0,0)),box('hdlr',str('mhlr'),str(pic?'vide':'soun'),empty(12),byte(0)),minf)
 return atom('trak',atom('tkhd',u32(7,0,0,pic?1:2,0,len),empty(8),u16(0,0,pic?0:256,0),matrix,u32(pic?W<<16:0,pic?H<<16:0)),mdia)
}
const wave=fs.readFileSync(require('path').join(__dirname,'../Audio/SkyTide-06.wav')).subarray(44);assert(wave.length===len*4)
const file=fs.openSync('Moonwake.mov','w')
let offset=0
function write(b){assert(fs.writeSync(file,b)===b.length);offset+=b.length}
write(atom('ftyp',str('qt  '),u32(512),str('qt  ')))
const at=offset;write(atom('mdat'))
const data=Buffer.alloc(W*H*4),pixels=new Float32Array(data.buffer,data.byteOffset,W*H)
for(let i=0;i<288;i++){
 let k=0;while(k<data.length){let n=fs.readSync(0,data,k,data.length-k);assert(n>0);k+=n}
 const jpg=jpeg(pixels);video.push(offset);sizes.push(jpg.length);write(jpg)
 if(i===42||i===81||i===120||i===179||i===264)fs.writeFileSync('still-'+i+'.jpg',jpg)
 audio.push(offset);write(wave.subarray(i*8000,i*8000+8000))
}
fs.writeSync(file,u32(offset-at),0,4,at)
write(atom('moov',box('mvhd',u32(0,0,48000,len,65536),u16(256),empty(10),matrix,empty(24),u32(3)),track(true),track(false)))
fs.closeSync(file);fs.writeFileSync('frames.json',JSON.stringify({video,sizes}))



