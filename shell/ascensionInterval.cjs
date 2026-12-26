module.exports=async(q,solve)=>{
 const time='(\\d{1,2}(?::\\d\\d)?\\s*[ap]m)'
 const minute=s=>{const [h,m=0]=s.replace(/\s*[ap]m/i,'').split(':').map(Number);return h>=1&&h<=12&&m<60?60*(h%12+(/pm/i.test(s)?12:0))+m:NaN}
 const begin=q.match(new RegExp('(?:woke up at|opens at) '+time,'i')),end=q.match(new RegExp('(?:closed after|closes at) '+time,'i'))
 if(!begin||!end)return
 const ranges=prefix=>[...q.matchAll(new RegExp(prefix+time+'\\s+to\\s+'+time,'gi'))]
 const busy=ranges('(?:from|busy)\\s+'),choices=ranges('\\([A-Z]\\)\\s+')
 if(!choices.length||busy.length>128||choices.length>64)return
 const times=[...busy,...choices].flatMap(m=>m.slice(1).map(minute))
 if(times.some((v,i)=>!Number.isFinite(v)||(i%2&&v<=times[i-1])))return
 const answer=await solve([6,minute(begin[1]),minute(end[1]),busy.length,choices.length,...times])
 if(answer!==null&&answer>=0&&answer<choices.length)return {text:choices[answer][0].slice(0,3)}
}
