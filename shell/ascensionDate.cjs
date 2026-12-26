'use strict'
const months='jan feb mar apr may jun jul aug sep oct nov dec'.split(' ')
const weekdays='sunday monday tuesday wednesday thursday friday saturday'.split(' ')
const ordinal='first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split(' ')
const counts='zero one two three four five six seven eight nine ten eleven twelve'.split(' ')
function number(s){
 if(/^\d+(?:st|nd|rd|th)?$/.test(s))return parseInt(s,10)
 if(s==='a'||s==='an')return 1
 if(ordinal.includes(s))return ordinal.indexOf(s)+1
 return counts.includes(s)?counts.indexOf(s):NaN
}
function offset(s){
 const days={today:0,yesterday:-1,tomorrow:1,'the day before yesterday':-2,'the day after tomorrow':2}
 if(Object.hasOwn(days,s))return [0,days[s]]
 const v=s.match(/^(\w+) (hour|day|week|month|year)s? (ago|later|from now|from today|before today|after today)(?: from today)?$/)
 if(!v)return
 const n=number(v[1])*(/ago|before/.test(v[3])?-1:1)
 if(!Number.isInteger(n)||Math.abs(n)>9999||v[2]==='hour'&&n%24)return
 return v[2]==='month'?[n,0]:v[2]==='year'?[n*12,0]:[0,v[2]==='week'?n*7:v[2]==='hour'?n/24:n]
}
const month=s=>months.indexOf(s.slice(0,3))+1
const end=(y,m)=>new Date(Date.UTC(y,m,0)).getUTCDate()
function nth(y,m,w,n){
 const first=new Date(Date.UTC(y,m-1,1)).getUTCDay()
 const d=1+(weekdays.indexOf(w)-first+7)%7+7*(n-1)
 if(weekdays.includes(w)&&d<=end(y,m))return [y,m,d]
}
function calendarDate(s){
 let z
 if((z=s.match(/\b(christmas eve|christmas day|new year's eve|new year's day|halloween|us thanksgiving) (?:of |in )?(\d{4})/))){
  const y=+z[2]
  if(z[1]==='us thanksgiving')return nth(y,11,'thursday',4)
  return [y,...({'christmas eve':[12,24],'christmas day':[12,25],"new year's eve":[12,31],"new year's day":[1,1],halloween:[10,31]})[z[1]]]
 }
 if((z=s.match(/palindrome day of (\d{4})/))&&s.includes('mmddyyyy')){
  const md=[...z[1]].reverse().join('')
  return [+z[1],+md.slice(0,2),+md.slice(2)]
 }
 if((z=s.match(/today is the (\w+) (\w+day) of (?:(\w+) )?(\d{4})/)))
  return nth(+z[4],z[3]?month(z[3]):1,z[2],number(z[1]))
 if((z=s.match(/the (\w+) day of (?:the (\w+) (month|quarter) of |([a-z]+) (?:in )?)?(\d{4})/))){
  const y=+z[5],last=z[1]==='last'
  const m=z[2]?number(z[2])*(z[3]==='quarter'?3:1)-(z[3]==='quarter'&&!last?2:0):z[4]?month(z[4]):last?12:1
  return [y,m,last?end(y,m):number(z[1])]
 }
 const year=s.match(/\b\d{4}\b/)?.[0]
 if((z=s.match(/\b(\d{1,2})\/(\d{1,2})(?:\/(\d{4}))?\b/))){
  const [m,d]=/day before the month|dd\/mm\/yyyy/.test(s)?[+z[2],+z[1]]:[+z[1],+z[2]]
  return [+(z[3]||year),m,d]
 }
 for(const a of s.matchAll(/\b([a-z]+)\.? (\d{1,2})(?:st|nd|rd|th)?\b(?:,? (\d{4}))?/g))
  if(month(a[1]))return [+(a[3]||year),month(a[1]),+a[2]]
}
// A packet applies days, months, days to establish today, then the query offset.
function anchor(s){
 let z
 if(s.includes('thinks today')){
  const who=s.match(/(\w+) is correct\b/)?.[1]
  const claim=[...s.matchAll(/(\w+) thinks today is ([^,.]+)/g)].find(x=>x[1]===who)
  if(!claim)return
  s='today is '+claim[2]
 }
 if((z=s.match(/(\d{4}) is coming in (\d{1,5}) hours/)))return [+z[1],1,1,-Math.ceil(+z[2]/24),0,0]
 if((z=s.match(/the (\w+) of each month starting (?:from )?(?:the )?(\w+) (?:of )?(\d{4}).*? (\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth) \w+ .*?today/))){
  return [+z[3],month(z[2]),number(z[1]),0,number(z[4])-1,0]
 }
 const base=calendarDate(s)
 if(!base)return
 if((z=s.match(/\b(\w+)(?:-year(?:-old)?|th|st|nd|rd)? (?:work |wedding )?(?:anniversary|birthday)/))&&s.includes('today')){
  const years=z[1]==='golden'?50:z[1]==='silver'?25:number(z[1])
  const at=s.match(/(\w+) day at work/)
  return [...base,at?1-number(at[1]):0,years*12,0]
 }
 if((z=s.match(/(?:bought|acquired) (\d+) \w+.*? (\w+) per day/))&&s.includes('ran out'))
  return [...base,Math.ceil(+z[1]/number(z[2])),0,0]
 if((z=s.match(/(\w+) days? (?:have|has) passed/)))return [...base,number(z[1]),0,0]
 if((z=s.match(/(\w+) days? away from now/)))return [...base,-number(z[1]),0,0]
 if((z=s.match(/(delayed|postponed) by (\w+) days? to today/)))return [...base,number(z[2]),0,0]
 if((z=s.match(/in fact .*?which is (\w+) days? (later|earlier)/)))return [...base,number(z[1])*(z[2]==='later'?1:-1),0,0]
 const relative=s.match(/\b(\w+ (?:days?|weeks?|months?|years?|hours?) (?:ago|later|from today|from now)) (?:is|was|will be)\b/)||
  s.match(/\b(\w+ (?:days?|weeks?|months?|years?|hours?) ago)$/)||
  s.match(/\b(the day before yesterday|the day after tomorrow|tomorrow|yesterday|today)\b(?!'s)/)
 if(relative){
  const a=offset(relative[1])
  if(a)return [...base,-a[1],-a[0],0]
 }else if(/current local time|is celebrating|this is the/.test(s))return [...base,0,0,0]
}
module.exports=async(q,solve)=>{
 const parts=q.trim().split(/\s+options:\s*/i)
 const match=parts[0].toLowerCase().replace(/\s+/g,' ').match(/^(.+?)\.\s+what (?:is|was|will be) the date (.+?)(?: in mm\/dd\/yyyy)?\?$/)
 if(!match)return
 const delta=offset(match[2])
 if(!delta)return
 const a=anchor(match[1])
 if(!a||a.some(n=>!Number.isSafeInteger(n)||Math.abs(n)>120000))return
 const [y,m,d]=a
 if(y<1000||m<1||m>12||d<1||d>end(y,m))return
 let result=await solve([5,...a,...delta])
 // Clamp a missing day in the target month (e.g. leap-day anniversaries).
 if(result===-1&&delta[0]){
  const today=await solve([5,...a,0,0])
  if(!today||today<0)return
  const year=Math.floor(today/10000),mo=Math.floor(today/100)%100
  const target=new Date(Date.UTC(year,mo+delta[0],0))
  if(today%100<=target.getUTCDate())return
  result=await solve([5,year,mo,target.getUTCDate(),0,0,0,...delta])
 }
 if(!result||result<0)return
 const digits=String(result),date=digits.slice(4,6)+'/'+digits.slice(6)+'/'+digits.slice(0,4)
 if(!parts[1])return {text:date}
 const found=[...parts[1].matchAll(/\(([A-Z])\)\s+(\d{2}\/\d{2}\/\d{4})/g)].filter(x=>x[2]===date)
 if(found.length===1)return {text:'('+found[0][1]+')'}
}


