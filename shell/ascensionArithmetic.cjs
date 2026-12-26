'use strict';
// Parse only complete integer expressions. Never evaluate user code.
module.exports=async function calculate(q,ask){
 if(q.length>220)return;
 const raw=q.trim().replace(/^(?:what is|calculate|compute|solve|evaluate|berechne|rechne|calcule|calcula|calcolare|calcol[a]|tính|bereken|oblicz|вычисли|hesapla|احسب|חשב|गणना करें|計算してください|계산하세요|计算|beregn|υπολόγισε|laske|kira|beräkna|hesabu|คำนวณ)\s*[:：]?\s*/iu,'').replace(/\s*=?\s*[?？.!]?\s*$/u,'').replace(/×/g,'*').replace(/−/g,'-');
 if(!/^[0-9()\s+*-]+$/.test(raw)||!/[+*-]/.test(raw))return;
 const tokens=raw.match(/[0-9]+|[()+*-]/g)||[];
 if(tokens.length>40)return;
 const out=[];let i=0;
 function expr(min){
  let t=tokens[i++],v;
  if(t==='−'||t==='-'){out.push('0');v=-expr(3);out.push('-')}
  else if(t==='('){v=expr(0);if(tokens[i++]!==')')throw Error()}
  else if(/^\d{1,7}$/.test(t)){v=Number(t);out.push(String(v))}
  else throw Error();
  for(;;){
   let op=tokens[i],prec=op==='*'?2:op==='+'||op==='-'?1:0;
   if(prec<=min)break;
   i++;let b=expr(prec);v=op==='*'?v*b:op==='+'?v+b:v-b;
   if(!Number.isSafeInteger(v)||Math.abs(v)>99999999)throw Error();
   out.push(op)
  }
  return v
 }
 let expected;
 try{expected=expr(0)}catch{return}
 if(i!==tokens.length||out.length<3)return;
 const answer=await ask('/calc '+out.join(' '));
 if(answer==='Result: '+expected)return {text:raw+' = '+expected};
}
