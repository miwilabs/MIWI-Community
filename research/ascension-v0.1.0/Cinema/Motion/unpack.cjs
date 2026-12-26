const fs=require("fs"),buf=Buffer.alloc(1280*720*4), data=new Float32Array(buf.buffer), out=Buffer.alloc(1280*720*3)
for(;;){
 let pos=0
 while(pos<buf.length){const n=fs.readSync(0,buf,pos,buf.length-pos);if(!n)process.exit(pos?1:0);pos+=n}
 for(let i=0;i<data.length;i++){const x=data[i];out[3*i]=x>>16;out[3*i+1]=x>>8;out[3*i+2]=x}
 fs.writeSync(1,out)
}
