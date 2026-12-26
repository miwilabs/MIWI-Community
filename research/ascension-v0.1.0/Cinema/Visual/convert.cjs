const fs=require('fs')
let fd=fs.openSync('base.rgb','r'),o=fs.openSync('sky.rgb','w'),k=fs.openSync('koi.rgb','w')
let src=Buffer.alloc(1280*720*4),s=new Float32Array(src.buffer),out=Buffer.alloc(1280*720*3),sm=Buffer.alloc(128*72*3)
for(let i=0;i<288;i++){
 if(fs.readSync(fd,src,0,src.length)!==src.length)throw Error('missing '+i)
 for(let j=0;j<s.length;j++){let v=s[j]|0;out[3*j]=v>>16;out[3*j+1]=(v>>8)&255;out[3*j+2]=v&255}
 for(let y=0;y<72;y++)for(let x=0;x<128;x++)for(let c=0;c<3;c++){
 let n=0;for(let dy=0;dy<10;dy++)for(let dx=0;dx<10;dx++)n+=out[((y*10+dy)*1280+x*10+dx)*3+c]
 sm[(y*128+x)*3+c]=Math.round(n/100)
 }
 fs.writeSync(o,sm);if(i>=144&&i<240)fs.writeSync(k,out)
}
fs.closeSync(fd);fs.closeSync(o);fs.closeSync(k)
