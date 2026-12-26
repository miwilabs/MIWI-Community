'use strict';
// English quantity frames. Build one integer expression only when the cues
// and requested operation agree. The native calculator must confirm it.
const words = 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split(' ');
const nums = new Map(words.map((word,i)=>[word,String(i)]));
for(const [i,w] of 'thirty forty fifty sixty seventy eighty ninety'.split(' ').entries())nums.set(w,String(30+i*10));
function normalize(s){
 return s.toLowerCase().replace(/(\d),(?=\d{3}\b)/g,'$1').replace(/’/g,"'")
  .replace(/\b(?:a|one) dozen\b/g,'12').replace(/\b(\d+) dozen\b/g,'$1 groups of 12')
  .replace(/\b[a-z]+\b/g,w=>nums.get(w)??w).replace(/\s+/g,' ').trim()
}
function lit(n){return {v:n,rpn:String(n),label:String(n)}}
function op(a,sign,b){
 if(!a||!b||!['+','-','*','/'].includes(sign))return null;
 const v=sign==='+'?a.v+b.v:sign==='-'?a.v-b.v:sign==='*'?a.v*b.v:a.v/b.v;
 if(!Number.isSafeInteger(v)||v<0||v>1000000000)return null;
 return {v,rpn:a.rpn+' '+b.rpn+' '+sign,label:'('+a.label+' '+sign+' '+b.label+')'}
}
const plus=(a,b)=>op(a,'+',b),minus=(a,b)=>op(a,'-',b),times=(a,b)=>op(a,'*',b),div=(a,b)=>op(a,'/',b);
const container=/^(?:groups?|packs?|packets?|bags?|boxes|box|sets?|cartons?|crates?|batches|rows?|pairs?|baskets?|bundles?|cases?|trays?|containers?|teams?|classes|stacks?|tables?|shelves|jars?|bottles?|lots?|plates?|piles?|dozens?|packages?)$/;
const timeUnit=/^(?:days?|weeks?|months?|years?|hours?|minutes?|seconds?|nights?|trips?|rounds?|times?)$/;
const loss=/\b(?:g(?:ive|ave)s?|los(?:e|es|t)|spen(?:t|ds?)|sells?|sold|ate|eats?|used?|uses|donate[sd]?|discard(?:ed|s)?|remov(?:e[sd]?)|pays?|paid|le(?:nd|nt)s?|took|take[sn]?|breaks?|broke|hand(?:s|ed)? out|sends?|sent|throws?|threw|drank|drinks?|drops?|dropped|leaves?|left|burns?|burned|buys?|bought)\b/;
const gain=/\b(?:gets?|got|received?|receives|earns?|earned|found|finds?|collects?|collected|adds?|added|wins?|won|bought|buys?|gains?|gained|brings?|brought|obtains?|obtained|more|another|extra|additional|given|delivered|joins?|joined|arrived?|arrives|made|makes?|picks?|picked)\b/;
const money=/\b(?:money|dollars?|costs?|spend|spent|price|pay|paid|earn|earned|make|made|change|revenue|cash|profit)\b/;
const total=/\b(?:total|all|altogether|together|combined|sum|between them)\b/;
const left=/\b(?:remain(?:s|ing)?|left(?:over)?|now|still|change|end|finally|after|have|has|keeps?|stays?)\b/;
const delta=/\b(?:more|less|fewer|higher|lower|longer|shorter|older|younger|difference|further|farther|greater|taller|heavier|lighter)\b/;
const unitPrice=/\b(?:each|apiece|per|every|a piece|at a rate|for each)\b/;
const unit=(s)=>s.replace(/ies$/,'y').replace(/s$/,'');
function parse(q){
 if(typeof q!=='string'||q.length>1300||!/\?\s*$/.test(q)||/^[!\/]|[<>={}]|\d[.:/-]\d|[£€]|\b(?:prescription|dose|mg|patient|medicine|interest|tax|mortgage|insulin|investment|probability|average|mean|ratio|speed|squared?|cubed?|area|perimeter|hundred|thousand|million|quarter|third|yesterday's|at least|at most|minimum|maximum|round up|round down|respectively)\b/i.test(q))return;
 const s=normalize(q);
 if(/\d\s+\d|\d ?(?:am|pm)\b/.test(s))return;
 const start=s.search(/\b(?:how (?:many|much|long|far|old|large|high)|what (?:is|was|will|would|are|amount|number|does))\b/);
 if(start<0||s.slice(0,start).includes('?'))return;
 const query=s.slice(start),story=s.slice(0,start);
 if(!story||/\d|(?:twice|half|double|triple)\b/.test(query))return;
 const marks=[...story.matchAll(/\$?\d+%?/g)];
 if(!marks.length||marks.length>9)return;
 const slots=marks.map((match,i)=>{
  const tok=match[0],end=match.index+tok.length;
  const before=story.slice(i?marks[i-1].index+marks[i-1][0].length:0,match.index);
  const after=story.slice(end,marks[i+1]?.index);
  const name=after.match(/^\s*(?:(?:more|other|additional|extra|new)\s+)?([a-z]+)/)?.[1]||'';
  return {n:lit(Number(tok.replace(/[$%]/g,''))),before,after,name,price:tok.startsWith('$')||/^dollars?$/.test(name),percent:tok.endsWith('%')||name==='percent'}
 });
 if(slots.some(x=>x.n.v>10000000))return;
 const [a,b,c]=slots,N=slots.length;
 const tail=slots.at(-1).after;
 const atEnd=left.test(query),all=total.test(query),cash=money.test(query);
 if(slots.some(x=>x.percent)){
  if(N!==2||a.percent===b.percent)return;
  const pct=a.percent?a:b,base=a.percent?b:a;
  if(pct.n.v>100)return;
  const part=div(times(base.n,pct.n),lit(100));
  if(/\b(?:decrease|decreased|reduced|discount|off|lost|removed)\b/.test(story)&&!/\b(?:save|saved|discount|decrease|lost)\b/.test(query))return minus(base.n,part);
  if(/\b(?:increase|increases|increased|raises?|grew|grows?|more)\b/.test(story)&&!/\b(?:increase|gain|more)\b/.test(query))return plus(base.n,part);
  if(/\b(?:remaining|left|rest|others?)\b/.test(query))return minus(base.n,part);
  if(!all)return part;
  return;
 }
 // Relational frames and chained comparisons.
 const relative=/\b(?:twice|double|triple|half)\b/;
 if(relative.test(story)||slots.some(x=>/^\s*(?:more|fewer|less|older|younger|taller|shorter)\b[^.?!]*\bthan\b/.test(x.after))){
  const links=[...story.matchAll(/\b(twice|double|triple|half)\b|\b(\d+) (more|fewer|less|older|younger|taller|shorter)\b[^.?!]*?\bthan\b/g)];
  if(!links.length||links.length>1||N!==(links[0][1]?1:2)||links[0].index<marks[0].index||/\b(?:ago|from now|before|originally|original|as many as .* and )\b/.test(query))return;
  const [,mult,,cmp]=links[0];
  const other=mult?(mult==='half'?div(a.n,lit(2)):times(a.n,lit(mult==='triple'?3:2))):/more|older|taller/.test(cmp)?plus(a.n,b.n):minus(a.n,b.n);
  if(all)return plus(a.n,other);
  if(delta.test(query))return other&&minus(other.v>=a.n.v?other:a.n,other.v>=a.n.v?a.n:other);
  if(/\bthan\b/.test(query))return;
  const subject=story.slice(0,links[0].index).split(/[.,;]|\band\b/).at(-1).trim().split(' ')[0];
  if(subject&&query.split(/\W+/).includes(subject)||/\b(?:she|he|they|it)\b/.test(query)||/half/.test(mult)&&atEnd)return other;
  return;
 }
 if(N<2)return;
 if(N===2){
  if(delta.test(query)&&!/\bthan\b/.test(query)&&/\b(?:needs?|needed|wants?|goal|requires?|required|enough|until|must|to go|target)\b/.test(s))return minus(a.n.v>=b.n.v?a.n:b.n,a.n.v>=b.n.v?b.n:a.n);
  if(/\bthan\b|\bdifference\b/.test(query))return minus(a.n.v>=b.n.v?a.n:b.n,a.n.v>=b.n.v?b.n:a.n);
  if(/\b(?:shared?|shares|split|divided?|divides|distributed?|distributes|dividing|equally|evenly)\b/.test(story)&&unitPrice.test(query)){
   if(/\b(?:among|between|into)\s*$/.test(a.after))return div(a.n,b.n);
   if(/\b(?:share|split|divide|receive)\b/.test(a.after))return div(b.n,a.n);
   return;
  }
  if(/\b(?:each|per|apiece)\b/.test(query)&&!unitPrice.test(story)&&/\b(?:total|paid|cost|spent|in all|altogether|equally|evenly)\b/.test(story)){
   if(a.price!==b.price&&cash)return a.price?div(a.n,b.n):div(b.n,a.n);
   if(container.test(a.name))return div(b.n,a.n);
   if(container.test(b.name))return div(a.n,b.n);
  }
  if(unitPrice.test(story)&&!unitPrice.test(query)){
   if(query.includes('how long')||timeUnit.test(b.name)&&query.includes('how many '+b.name))return;
   if(b.price&&a.price&&/how many/.test(query))return a.n.v>=b.n.v?div(a.n,b.n):div(b.n,a.n);
   if(/\b(?:how many|how much)\b/.test(query)&&/\b(?:fit|hold|need|fill)\b/.test(query)&&!all&&container.test(b.name)===false&&unit(a.name)===unit(b.name))return a.n.v>=b.n.v?div(a.n,b.n):div(b.n,a.n);
  }
 }
 // Bind adjacent counts and their local rates before applying transfers.
 const events=[];
 for(let i=0;i<N;i++){
  const x=slots[i],y=slots[i+1];
  const prev=x.before.split(/[,.;]|\b(?:and|then|but)\b/).at(-1);
  const between=x.after;
  const paired=y&&(
    (container.test(x.name)&&/\b(?:of|each|with|containing|holds?|contains?|has|have)\b/.test(between))||
    (!x.price&&y.price&&(/\b(?:each|apiece|per)\b/.test(y.after.split(/[.,;]/)[0])||/\b(?:each|at|per)\b/.test(between)))||
    (timeUnit.test(y.name)&&/\b(?:each|per|every|a day|a week|a month|an hour|daily|weekly|monthly)\b/.test(between))||
    (timeUnit.test(x.name)&&(/\b(?:each|per|every|a day|a week|a month|an hour|daily|weekly|monthly)\b/.test(y.after)||unitPrice.test(between)))||
    (N===2&&unitPrice.test(story)&&!unitPrice.test(query)&&!/\b(?:left|remaining|needed|need|rest|enough|until|can|how long|will it take)\b/.test(query))
  );
  if(paired){
   if(x.price!==y.price&&!cash&&!/\b(?:value|worth|income|salary|expenses|paid|price|balance|bill)\b/.test(query))return;
   const v=times(x.n,y.n);
   const third=slots[i+2];
   if(third&&timeUnit.test(third.name)&&unitPrice.test(y.after)&&!timeUnit.test(x.name)){
    events.push({v:times(v,third.n),prev});i+=2;
   }else{events.push({v,prev});i++}
  }else{
   if(timeUnit.test(x.name)&&N>2&&!slots.every(o=>timeUnit.test(o.name)))return;
   events.push({v:x.n,prev});
  }
 }
 if(events.some(e=>!e.v))return;
 if(events.length===1)return events[0].v;
 if(events.length===N&&unitPrice.test(story))return;
 if(slots.some(x=>x.price)&&!cash&&!query.includes('left'))return;
 if(N===2&&!a.price&&!b.price&&a.name&&b.name&&!all&&unit(a.name)!==unit(b.name)&&!gain.test(b.before)&&!loss.test(b.before)&&!/\b(?:of them|of which|of those)\b/.test(tail))return;
 let value=events[0].v;
 let changed=false;
 for(let i=1;i<events.length;i++){
  const {v,prev}=events[i];
  const purchase=/\b(?:buy|buys|bought|purchased?)\b/.test(prev);
  const sold=/\b(?:sell|sells|sold)\b/.test(prev);
  const paidOut=/\b(?:cost|spend|spent|pay|paid|spending|costs|bill)\b/.test(query);
  const out=purchase?cash&&!paidOut:sold?!(cash&&/\b(?:earn|make|earnings|revenue|made)\b/.test(query)):loss.test(prev);
  if(out&&!(paidOut&&loss.test(events[0].prev))){
   if(!atEnd&&!/\b(?:remain|rest|other|difference|profit|unsold|unspent|balance|change|afterwards)\b/.test(query))return;
   value=minus(value,v); changed=true;
  }else if(all||gain.test(prev)||purchase||paidOut||sold||/\b(?:in total|sum|added|combined|together)\b/.test(story)){
   value=plus(value,v); changed=true;
  }else if(/\b(?:remaining|left|rest|other)\b/.test(query)&&/\b(?:of them|of which|of those|are|were|remaining|rest)\b/.test(prev+' '+tail)){
   value=minus(value,v);changed=true;
  }else return;
 }
 if(changed)return value;
}
module.exports=async(q,ask)=>{
 const expr=parse(q);
 if(!expr||!expr.rpn.includes(' '))return null;
 const result=await ask('/calc '+expr.rpn);
 return result==='Result: '+expr.v?{text:expr.label.slice(1,-1)+' = '+expr.v}:null;
};

