'use strict'
// Bind a single commodity to an owner. Every clause must be consumed.
async function inventory(q,ask){
 if(q.length>550||!/^([a-z]+) (?:has|owns|starts with|had|bought) \d+ /i.test(q))return
 const clauses=q.toLowerCase().split(/\.\s+/)
 const target=clauses.pop().match(/^how many ([a-z]+) (?:does|did|will) ([a-z]+) (?:have|own|get|buy|have left|have now|have in total|have altogether)\?$/)
 if(!target||!clauses.length||clauses.length>8)return
 const [,kind,person]=target
 if(/^(dollars|pills|tablets|mg|doses|shares|units|years|minutes|hours|days)$/.test(kind))return
 const program=[],trace=[]
 let value=0
 for(let [i,line] of clauses.entries()){
  let m=line.match(/^(\w+) (has|owns|starts with|had|bought|buys|receives|gets|collects|gains|loses|sells|uses|gives away|donates) (\d{1,5}) (?:more )?(?:(?:boxes|bags|packs|crates|sets|groups) of (\d{1,4}) )?([a-z]+)$/)
  if(!m||m[5]!==kind||(!i&&m[1]!==person)||i&&m[1]!==person&&!/^(he|she|they)$/.test(m[1]))return
  if(i&&/^(has|owns|starts with|had)$/.test(m[2]))return
  const lost=/^(loses|sells|uses|gives away|donates)$/.test(m[2])
  const units=+m[3]*(+(m[4]||1))
  value+=lost?-units:units
  if(value<0||value>99999999)return
  program.push(m[3]);if(m[4])program.push(m[4],'*')
  if(i)program.push(lost?'-':'+')
  trace.push((i?lost?'− ':'+ ':'')+m[3]+(m[4]?' × '+m[4]:''))
 }
 if(program.length<3)return
 if(await ask('/calc '+program.join(' '))==='Result: '+value)return {text:kind+': '+trace.join(' ')+' = '+value}
}

// Only use whole quantities. Reject fractional intermediates before
// submitting the entire expression for native verification.
function literal(n){return {value:n,code:String(n),label:String(n)}}
function combine(a,sign,b){
 if(!a||!b)return
 const value=sign==='+'?a.value+b.value:sign==='-'?a.value-b.value:sign==='*'?a.value*b.value:a.value/b.value
 if(!Number.isSafeInteger(value)||value<0||value>99999999)return
 return {value,code:a.code+' '+b.code+' '+sign,label:'('+a.label+' '+sign+' '+b.label+')'}
}
const add=(a,b)=>combine(a,'+',b),sub=(a,b)=>combine(a,'-',b),mul=(a,b)=>combine(a,'*',b),div=(a,b)=>combine(a,'/',b)
const words=new Map()
for(const row of [
 'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty',
 'null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf',
 'cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce',
 'zéro un deux trois quatre cinq six sept huit neuf dix onze douze',
 'ноль один два три четыре пять шесть семь восемь девять десять'
])row.split(' ').forEach((w,i)=>{if(i>=2)words.set(w,String(i))})
const question=/\bhow (?:many|much|long|far|old)|\bwhat (?:is|was|will)|\bwie (?:viel|lange|weit|alt)|¿|combien|quel est|сколько|каков|多少|几[个天次本]|何[個人本枚円日時間]|いくら|wangapi|ngapi|kiasi gani|เท่าไร|กี่/u
const total=/\b(?:total|altogether|combined|together|in all|sum|insgesamt|zusammen|gesamt\w*|en tout|ensemble|juntos|tous)\b|всего|вместе|一共|总共|合計|全部で|合わせて|jumla|ทั้งหมด/u
const each=/\b(?:each|every|per|apiece|a day|a week|an hour|a month|a year|daily|weekly|monthly|pro|je|jeweils|jeden|jede|täglich|por|cada|par|chaque|chacun|kila)\b|кажд|за штуку|每|ごと|あたり|ต่[อ]/u
const cash=/\b(?:money|dollars?|costs?|spend|spent|pay|paid|price|earn|make|made|revenue|income|geld|kostet|kosten|verdient|bezahlt|dinero|dólares|cuesta|gasta|argent|coûte|gagne|paye)\b|доллар|денег|美元|多少钱|いくら|ドル|pesa|ดอลลาร์/u
const prices=/^\s*(?:dollars?\b|us-dollar|dólares|доллар|美元|ドル|euros?\b|ดอลลาร์)/
const fractions=/half|halb|mitad|moitié|половин|一半|半分|nusu|ครึ่ง/u
const doubles=/twice|double|doppelt|doble|вдвое|два раза|两倍|二倍|mara mbili|สองเท่า/u
const triples=/triple|dreifach|три раза|三倍/u
const times=/\b(?:times as|times more|mal so|veces más|veces la|fois plus)|倍/
const remaining=/\b(?:remaining|left|rest|remain|still|übrig|bleiben|quedan|queda|reste|restants?)\b|остал|剩|残り/
const difference=/how many (?:more|fewer|less)|how much (?:more|less)|difference|wie viel\w* (?:mehr|weniger)|cuánt\w+ (?:más|menos)|de plus que|на сколько|多多少/
const time=/^(?:days?|weeks?|hours?|months?|years?|minutes?|times?|tage?n?|wochen?|stunden?|monate?n?|jahre?n?|días?|semanas?|horas?|meses|años?|jours?|semaines?|heures?|mois|ans?|дней|часов|недель|天|周|小时|日|週間)$/
function model(raw){
 if(raw.length>950||/^[!\/]|[<>{}=]|\d[.:/–-]\d|[-−]\d|\b(?:mg|dose|medication|pills?|patient|insulin|tax|interest|investment|mortgage|profit|average|mean|ratio|square|area|round|minimum|maximum|at least|at most|hundred|thousand|million|quarter|third|dozen|yesterday|one more|one less)\b/i.test(raw))return
 const s=raw.toLowerCase().replace(/\s+/g,' ').replace(/(\d),(?=\d{3}\b)/g,'$1').replace(/\p{L}+/gu,w=>words.get(w)??w)
 let cut=s.search(question)
 if(cut>0&&/[。]/.test(s.slice(0,cut)))cut=s.lastIndexOf('。',cut)+1
 if(cut<1||!/[?？]$/.test(s)||/[?？]/.test(s.slice(0,-1))||/\d[, ]\d/.test(s))return
 const story=s.slice(0,cut),query=s.slice(cut)
 // A stated failure count is deducted once, even inside the question.
 if(/\d/.test(query)&&/did not grow|failed to (?:grow|sprout|germinate)|nicht angewachsen|no crecieron|не выросли/.test(query)&&
    /a day|per day|each day|pro tag|por día|в день/.test(story)&&
    !/[%$€]|twice|half|double|triple|every other/.test(s)){
  const parts=[...s.matchAll(/\d{1,6}(?!\d)/g)]
  if(parts.length===3&&!/\d{7}/.test(s)&&
     /^\s*(?:days|tagen|días|дней)[, ]/.test(s.slice(parts[1].index+parts[1][0].length))&&
     /^\s*(?:did not grow|failed to (?:grow|sprout|germinate)|nicht angewachsen|no crecieron|не выросли)/.test(s.slice(parts[2].index+parts[2][0].length))){
   const [perDay,days,failed]=parts.map(m=>literal(+m[0]))
   return sub(mul(perDay,days),failed)
  }
 }
 if(/\d|twice|half|double|triple/.test(query))return
 const nums=[...story.matchAll(/\d+/g)]
 if(!nums.length||nums.length>6||nums.some(m=>m[0].length>7))return
 const slots=nums.map((m,i)=>{
  const before=story.slice(i?nums[i-1].index+nums[i-1][0].length:0,m.index)
  const after=story.slice(m.index+m[0].length,nums[i+1]?.index)
  return {n:literal(+m[0]),before,after,unit:after.trim().match(/^\p{L}+/u)?.[0],price:/[$€£]\s*$/.test(before)||prices.test(after)}
 })
 const [x,y,z]=slots,[a,b,c,d]=slots.map(o=>o.n),N=slots.length
 const sum=total.test(query),money=cash.test(query),rate=each.test(story),delta=difference.test(query)
 const scales=[fractions,doubles,triples].filter(r=>r.test(story))
 // Two complementary outcomes with a known margin.
 if(N===2&&!rate&&!/draw|tied|ties|unentschieden|empate|ничь/.test(s)&&
    /^\s*(?:games|matches|spiele|partidos|игры|игр)(?=[ ,.])/u.test(x.after)&&
    /won $|haben $|ganó $|выиграли на $/.test(y.before)&&
    /more than .*lost|mehr gewonnen als verloren|más .*perdió|больше.*проиграли/.test(y.after)){
  const smaller=div(sub(a,b),literal(2))
  if(/win|won|gewonnen|ganó|выиграли/.test(query))return add(smaller,b)
  if(/lose|lost|verloren|perdió|проиграли/.test(query))return smaller
 }
 // Convert a recurring unit purchase from monthly to annual spending.
 if(N===2&&!x.price&&(y.price||/^\s*[$€]/.test(y.after))&&
    /\ba month|per month|pro monat|al mes|par mois|в месяц/.test(x.after)&&
    /each|jede|cada|chaque|кажд/.test(x.after+y.after)&&
    /in a year|annually|per year|in einem jahr|al año|par an|за год/.test(query)&&
    /pay|spend|cost|bezahlt|zahlt|paga|paie|платит/.test(query)&&!delta&&!scales.length&&!/%|discount|save/.test(s))
  return mul(mul(a,b),literal(12))
 // Convert elapsed hours to minutes before applying a production rate.
 if(N===2&&!money&&!delta&&!scales.length&&!remaining.test(query)&&
    /^\s*(?:hours?|stunden|horas|heures|часа|часов)(?=[ .,])/.test(x.after)&&
    / (?:per minute|a minute|each minute|pro minute|por minuto|par minute|в минуту)/.test(y.after)&&
    !/hour|minute|stunde|minuto|минут|час/.test(query)&&
    (query.includes(y.unit)||x.after.includes(y.unit)))
  return mul(mul(a,literal(60)),b)
 // Items per recipient times recipients times price per item.
 if(N===3&&!x.price&&!y.price&&(z.price||/^\s*[$€]/.test(z.after))&&
    /for each(?: of)? |für jede|para cada |pour chaque |для кажд/.test(x.after)&&
    /each|apiece|pro |cada |chacun|кажд/.test(z.before+z.after)&&
    /pay|spend|cost|bezahlt|zahlt|pagó|paga|paie|payé|заплатил/.test(query)&&
    !delta&&!scales.length&&!/%|discount|save|change|left|remaining/.test(s))
  return mul(mul(a,b),c)
 // Rewind both ages from a future sum and resolve the named person.
 const ages=story.match(/^(\p{L}+) (?:is (twice|thrice) as old as|ist (doppelt|dreimal) so alt wie) (\p{L}+)\. in \d+ (?:years|jahren)\b/u)
 if(ages&&N===2&&/sum of their ages|ages will total|summe ihres alters/.test(y.before)){
  const ratio=literal(/twice|doppelt/.test(ages[2]||ages[3])?2:3)
  const younger=div(sub(b,mul(a,literal(2))),add(ratio,literal(1)))
  const who=query.match(/^(?:how old is|wie alt ist) (\p{L}+)(?: now| heute)?\?$/u)?.[1]
  if(who===ages[1])return mul(younger,ratio)
  if(who===ages[4])return younger
 }
 // Bind the target before applying an additive offset to a scaled balance.
 const balance=story.match(/^(\p{L}+) (?:has|hat|tiene) (?:[$€]\s*)?\d+\s*[$€]?\s+(more than|less than|mehr als|weniger als|más que|menos que) (twice|thrice|doppelt|dreimal|el doble|el triple) /u)
 if(balance&&N===2&&/money|geld|dinero/.test(x.after)&&
    [x,y].every(slot=>slot.price||/^\s*[$€]/.test(slot.after))&&
    query.split(/[^\p{L}]+/u).includes(balance[1])&&!delta&&!sum&&!/%|spent|gave|lost/.test(s)){
  const scale=/twice|doppelt|doble/.test(balance[3])?2:3
  const offset=/less|weniger|menos/.test(balance[2])?sub:add
  return offset(mul(b,literal(scale)),a)
 }
 if(/%|percent|prozent|pour cent|por ciento/.test(s)){
  if(N!==2||scales.length||rate||sum||/%|percent|prozent/.test(query))return
  const pct=slots.filter(o=>/^\s*(%|percent|prozent|pour cent|por ciento)/.test(o.after))
  if(pct.length!==1||pct[0].n.value>100)return
  const base=pct[0]===x?b:a,part=div(mul(base,pct[0].n),literal(100))
  if(remaining.test(query))return sub(base,part)
  if(/discount| off\b|rabatt|descuento|réduction/.test(story))return /save|sparen|ahorra|économi/.test(query)?part:money?sub(base,part):undefined
  if(/increase|grew|increased|gestiegen|aumentó/.test(story))return /now|new|after|jetzt/.test(query)?add(base,part):undefined
  if(/^\s*(?:%|percent|prozent|por ciento|pour cent)\s+(?:of|von|de|из) /.test(pct[0].after)&&!delta&&!/pairs?|more|less|both|rest/.test(s))return part
  return
 }
 if(scales.length||times.test(story)){
  if(rate||remaining.test(query)||scales.length>1||/either|divided|split|half of|half the/.test(story))return
  let other
  if(N===1&&scales.length&&scales[0].test(x.after)){
   other=scales[0]===fractions?div(a,literal(2)):mul(a,literal(scales[0]===doubles?2:3))
  }else if(N===2&&!scales.length&&/^\s*(times as|mal so|倍)/.test(y.after))other=mul(a,b)
  if(!other)return
  if(sum)return add(a,other)
  if(delta)return other.value>=a.value?sub(other,a):sub(a,other)
  return
 }
 if(N<2)return
 if(N===2){
  if(/^\s*(more|fewer|less|older|younger)\b[^.]*\bthan\b/.test(y.after)){
   if(sum)return add(a,/^\s*(more|older)/.test(y.after)?add(a,b):sub(a,b))
   return
  }
  if(!rate&&delta&&x.unit===y.unit&&!time.test(x.unit)&&x.price===y.price&&!/equal|total|shared|if |would|could|after/.test(s))return a.value>=b.value?sub(a,b):sub(b,a)
  if(/equally|evenly|gleichmäßig|por igual|équitablement|поровну|平均/.test(story)&&each.test(query))return a.value>=b.value?div(a,b):div(b,a)
    if(rate&&!each.test(query)){
   if(/\b(?:every day|a day|per day|daily)\b|每天/.test(story)&&/\b(?:one|a) week\b|一周/.test(query)&&x.price!==y.price&&money&&/\b(?:per hour|an hour|each hour)\b|时薪/.test(story)&&/hours?|小时/.test(story))return mul(mul(a,b),literal(7))
   if(/week|month|year|周|年|月|每打|alt ist|seit /.test(query)||time.test(x.unit)&&x.unit===y.unit)return
   if(x.price&&y.price&&!money&&/how many|wie viele|cuánt|combien|сколько/.test(query))return a.value>=b.value?div(a,b):div(b,a)
   if(x.price!==y.price&&money&&!remaining.test(query)&&!delta&&!/change|save|enough|need|afford|left|rest/.test(query)){
    if(/minutes?|minuten|minutos/.test(story)&&/hour|stunde|hora|heure/.test(story))return div(mul(a,b),literal(60))
    return mul(a,b)
   }
   if(!x.price&&!y.price&&sum&&!delta&&!remaining.test(query)&&(time.test(x.unit)||time.test(y.unit)))return mul(a,b)
  }
 }
 if(N===3&&slots.filter(o=>o.price).length===1&&money&&rate&&!remaining.test(query)&&!delta&&time.test(z.unit)&&each.test(x.after)&&each.test(y.after))return mul(mul(a,b),c)
 if(N===4&&x.price!==y.price&&z.price!==slots[3].price&&each.test(x.after+y.after)&&each.test(z.after+slots[3].after)&&money&&sum)return add(mul(a,b),mul(c,d))
 if(N>=3&&slots.at(-1).price&&slots.slice(0,-1).every(o=>!o.price)&&money&&remaining.test(story)&&each.test(slots.at(-1).after)&&/sell|sold|verkauf|vend|прода|卖|売/.test(story)){
  return mul(slots.slice(1,-1).reduce((v,o)=>sub(v,o.n),a),slots.at(-1).n)
 }
}
module.exports=async(q,ask)=>{
 const exact=await inventory(q,ask)
 if(exact)return exact
 const expr=model(q)
 if(expr&&await ask('/calc '+expr.code)==='Result: '+expr.value)return {text:expr.label.slice(1,-1)+' = '+expr.value}
}


