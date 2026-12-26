'use strict'
// Direction, subject and object are independent of the language used to ask.
// An isolated pair query can follow a prior user turn. Never use assistant text as a premise.
const patterns=[
 ['@ is older than #','@ is younger than #','Who is older'],
 ['@ ist älter als #','@ ist jünger als #','Wer ist älter'],
 ['@ é mais velho que #','@ é mais novo que #','Quem é mais velho'],
 ['@ lớn tuổi hơn #','@ ít tuổi hơn #','Ai lớn tuổi hơn'],
 ['@ est plus âgé que #','@ est plus jeune que #','Qui est plus âgé'],
 ['@ es mayor que #','@ es menor que #','Quién es mayor'],
 ['@ è più anziano di #','@ è più giovane di #','Chi è più anziano'],
 ['@ is ouder dan #','@ is jonger dan #','Wie is ouder'],
 ['@ jest starszy od #','@ jest młodszy od #','Kto jest starszy'],
 ['@ старше #','@ младше #','Кто старше'],
 ["@ # kişisinden daha yaşlı","@ # kişisinden daha genç","Kim daha yaşlı"],
 ['@ أكبر سنا من #','@ أصغر سنا من #','من الأكبر سنا'],
 ['@ מבוגר יותר מ#','@ צעיר יותר מ#','מי מבוגר יותר'],
 ['@ # से बड़ा है','@ # से छोटा है','कौन बड़ा है'],
 ['@は#より年上です','@は#より年下です','年上は誰ですか'],
 ['@는 #보다 나이가 많다','@는 #보다 나이가 적다','누가 더 나이가 많나요'],
 ['@比#年长','@比#年轻','谁年长'],
 ['@ er ældre end #','@ er yngre end #','Hvem er ældre'],
 ['@ είναι μεγαλύτερος από #','@ είναι μικρότερος από #','Ποιος είναι μεγαλύτερος'],
 ['@ on vanhempi kuin #','@ on nuorempi kuin #','Kumpi on vanhempi'],
 ['@ lebih tua daripada #','@ lebih muda daripada #','Siapa lebih tua'],
 ['@ er eldre enn #','@ er yngre enn #','Hvem er eldre'],
 ['@ är äldre än #','@ är yngre än #','Vem är äldre'],
 ['@ ana umri mkubwa kuliko #','@ ana umri mdogo kuliko #','Nani ana umri mkubwa'],
 ['@อายุมากกว่า#','@อายุน้อยกว่า#','ใครอายุมากกว่า']
]
const name='([\\p{L}\\p{M}][\\p{L}\\p{M}\\d_-]{0,30})'
const rules=patterns.flatMap(([a,b])=>[a,b].map((s,i)=>[new RegExp('^'+s.replace(/[@#]/g,name)+'$','iu'),i]))
const question=new RegExp('^[¿]?('+patterns.map(a=>a[2]).join('|')+')\\s*[:：,]?\\s*'+name+'\\s*[,，،/]\\s*'+name+'\\s*[?？؟]$','iu')
async function compare(q,history,solve){
 if(!/[?？؟]$/.test(q)||q.length>1500)return
 let clauses=q.normalize('NFC').split(/[.;。؛।]+/u).map(x=>x.trim()).filter(Boolean)
 let ask=question.exec(clauses.pop()||'')
 if(!ask)return
 if(!clauses.length&&Array.isArray(history)){
  const last=history.slice(-8).reverse().find(h=>h.role==='user')
  if(typeof last?.content==='string')clauses=last.content.normalize('NFC').split(/[.;。؛।]+/u).map(x=>x.trim()).filter(Boolean)
 }
 if(!clauses.length||clauses.length>20)return
 const names=[],facts=[]
 function idx(s){const k=s.toLowerCase();if(!names.includes(k))names.push(k);return names.indexOf(k)}
 for(let s of clauses){
  let found=false
  for(const [re,reverse] of rules){
   let m=re.exec(s)
   if(!m)continue
   facts.push(reverse?2:1,idx(m[1]),idx(m[2]));found=true;break
  }
  if(!found)return
 }
 let x=idx(ask[2]),y=idx(ask[3])
 if(names.length>8||x===y)return
 const result=await solve([2,names.length,facts.length/3,2,...facts,1,x,y,2,x,y])
 if(result===0||result===1)return {text:ask[2+result]}
 if(result===-2)return {text:'Contradictory facts. Check the comparisons.'}
 if(result===-1)return {text:'Insufficient evidence to order these two.'}
}
module.exports={compare,patterns}
