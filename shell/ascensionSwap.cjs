'use strict'
// Interpret a list of assignments, a sequence of pairwise exchanges and a final ownership query.
module.exports=async function swap(q,solve){
 const parts=q.split(/\s+(?:Options|Choices):\s*/i)
 if(parts.length>2)return
 let [init,...events]=parts[0].slice(parts[0].lastIndexOf(':')+1).split(/\.\s+/)
 if(events.length<2)return
 const key=s=>s.trim().toLowerCase().replace(/^(?:a|an|the)\s+/,'').replace(/[.?]$/,'')
 const who=[],items=[]
 for(const statement of init.split(/,\s*(?:and\s+)?/i)){
  const m=statement.trim().match(/^(\w+) (?:has|gets|holds|owns|is holding|is playing|is dancing with|is assigned to|is reading|is wearing) (.+)$/i)
  if(!m)return
  who.push(key(m[1]));items.push(key(m[2]))
 }
 if(new Set(who).size!==who.length||who.length<2||who.length>64)return
 const end=events.pop().replace(/^at the end[^,]*,\s*/i,'').match(/^(?:what (?:does|is) )?(\w+) (?:has|is playing|is dancing with|is reading|is wearing|owns|hold|have|holds|holding)(?: the| a| an)?[?.]?$/i)
 if(!end)return
 const id=who.indexOf(key(end[1]));if(id<0)return
 if(/^(?:Throughout the song, the dancers often trade partners|As the semester proceeds, they start trading around the new books)$/i.test(events[0])||/^As .+?, pairs of .+? (?:occasionally )?(?:trade|swap|exchange) [\w ]+$/i.test(events[0]))events.shift()
 const swaps=[]
 for(const evt of events){
  const m=evt.match(/^(?:(?:first|then|next|finally),?\s+)?(\w+) and (\w+) (?:swap|trade|exchange|switch)(?: [a-z ]+)?$/i)
  if(!m)return
  swaps.push(who.indexOf(key(m[1])),who.indexOf(key(m[2])))
 }
 if(swaps.some(x=>x<0)||!swaps.length||swaps.length>400)return
 const x=await solve([4,who.length,swaps.length/2,id,...swaps])
 if(x===null||x<0)return
 if(!parts[1])return {text:items[x]}
 const opts=parts[1].split(/\(([A-Z])\)\s+/).slice(1)
 let answers=[]
 for(let j=0;j<opts.length;j+=2)if(key(opts[j+1])===items[x])answers.push('('+opts[j]+')')
 if(answers.length===1)return {text:answers[0]}
}
