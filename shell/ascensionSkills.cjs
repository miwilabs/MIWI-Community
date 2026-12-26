'use strict';
const words=`teach|test|undo|price|tax|total|Examples needed|No matching rule
lehre|prüfe|zurück|preis|steuer|summe|Beispiele nötig|Keine passende Regel
ensine|teste|desfaça|preço|imposto|total|Faltam exemplos|Nenhuma regra compatível
dạy|kiểm tra|hoàn tác|giá|thuế|tổng|Cần ví dụ|Không có quy tắc phù hợp
apprends|vérifie|annule|prix|taxe|total|Exemples requis|Aucune règle compatible
enseña|prueba|deshaz|precio|impuesto|total|Faltan ejemplos|Ninguna regla coincide
insegna|prova|annulla|prezzo|imposta|totale|Servono esempi|Nessuna regola compatibile
leer|toets|herstel|prijs|belasting|totaal|Voorbeelden nodig|Geen passende regel
ucz|sprawdź|cofnij|cena|podatek|suma|Potrzebne przykłady|Brak pasującej reguły
обучи|проверь|отмени|цена|налог|итог|Нужны примеры|Нет подходящего правила
öğret|dene|geri al|fiyat|vergi|toplam|Örnek gerekli|Uygun kural yok
علّم|اختبر|تراجع|سعر|ضريبة|مجموع|أحتاج إلى أمثلة|لا توجد قاعدة مطابقة
למד|בדוק|בטל|מחיר|מס|סך|דרושות דוגמאות|אין כלל מתאים
सिखाओ|जाँचो|हटाओ|कीमत|कर|कुल|उदाहरण चाहिए|कोई मेल नहीं
教える|確認|戻す|価格|税|合計|例が必要です|一致する規則がありません
가르치기|확인|취소|가격|세금|합계|예시가 필요합니다|일치하는 규칙이 없습니다
教会|测试|撤销|价格|税|总计|需要示例|没有匹配的规则
lær|afprøv|fortryd|pris|skat|beløb|Eksempler kræves|Ingen regel passer
δίδαξε|έλεγξε|αναίρεσε|τιμή|φόρος|σύνολο|Χρειάζονται παραδείγματα|Καμία αντιστοιχία
opeta|kokeile|kumoa|hinta|vero|summa|Tarvitaan esimerkkejä|Ei sopivaa sääntöä
ajar|uji|undur|harga|cukai|jumlah|Contoh diperlukan|Tiada peraturan sepadan
lær opp|sjekk|angre|pris|skatt|sum|Trenger eksempler|Ingen regel passer
lär|testa|ångra|pris|skatt|summa|Exempel behövs|Ingen regel passar
fundisha|jaribu|tengua|bei|kodi|jumla|Mifano inahitajika|Hakuna kanuni inayofaa
สอน|ทดสอบ|ย้อนกลับ|ราคา|ภาษี|รวม|ต้องการตัวอย่าง|ไม่พบกฎที่ตรงกัน`.split('\n').map(line=>line.split('|'));
const labels=new Map(),verbs=new Map();
for(const [locale,row] of words.entries()){
 for(let i=0;i<3;i++){
  if(!verbs.has(row[i]))verbs.set(row[i],{locale,action:i});
  labels.set(row[i+3],i)
 }
}
function parse(input){
 if(typeof input!=='string'||input.length>1000)return;
 const s=input.normalize('NFC').trim().toLowerCase().replace(/[：]/g,':').replace(/(\d)→/g,'$1->');
 const parts=s.match(/^([^:]{1,24}):\s*(.+)$/u);
 if(!parts)return;
 const v=verbs.get(parts[1].trim());
 if(!v)return;
 const {locale,action}=v;
 const body=parts[2].trim();
 const m=body.match(/^([\p{L}\p{M}\d_-]{1,32})(?:\s+(.+))?$/u);
 const id=t=>labels.get(t)??t;
 if(action===1){
 const q=body.match(/^(.+?)\s+(\d{1,3})[?？]?$/);
 if(!q||+q[2]>100)return;
 const path=q[1].split(/\s*(?:>|→)\s*/);
 if(path.length>8||!path.every(t=>/^[\p{L}\p{M}\d_-]{1,32}$/u.test(t)))return;
 return {...v,path:path.map(id),x:+q[2]}
 }
 if(!m)return;
 const name=id(m[1]);
 if(action===2)return m[2]?undefined:{...v,name};
 if(!m[2])return;
 const pairs=m[2].split(/[\s,;，]+/);
 if(pairs.length>16)return;
 const points=[];
 for(const pair of pairs){
 const a=pair.match(/^(\d{1,3})(?:=|->)(\d{1,5})$/);
 if(!a||+a[1]>100||+a[2]>10999)return;
 points.push(+a[1],+a[2])
 }
 return {...v,name,points}
}
async function learn(ask,points){
 const line=await ask('/skill '+points.length/2+' '+points.join(' '));
 if(!/^\d+,\d+,\d+$/.test(line))throw Error('Skill verification failed');
 const [count,probe,c]=line.split(',').map(Number);
 if(count!==1)return {count,probe,points};
 if(c>1999)throw Error('Invalid skill');
 return {count,program:Uint16Array.of(c)}
}
async function handle(ask,input,history){
 const cmd=parse(input);if(!cmd)return;
 const w=words[cmd.locale],label=k=>typeof k==='number'?w[k+3]:k;
 const stacks=new Map();
 let result;
 for(const message of [...(Array.isArray(history)?history.slice(-8):[]),{role:'user',content:input}]){
 if(message?.role!=='user')continue;
 const t=parse(message.content);
 if(!t||t.action===1)continue;
 const stack=stacks.get(t.name)||[];
 if(t.action===2)stack.pop();
 else{
 const pending=stack.at(-1);
 const pts=t.points.length===2&&pending?.count>1&&pending.probe===t.points[0]?[...pending.points,...t.points]:t.points;
 if(pts.length>32)return w[7];
 const item=await learn(ask,pts);
 if(item.count)stack.push(item);
 
 result=item
 }
 stacks.set(t.name,stack)
 }
 if(cmd.action===0&&!result?.count)return w[7];
 const path=cmd.path??[cmd.name],codes=[];
 for(const id of path){
 const entry=stacks.get(id)?.at(-1);
 if(!entry)return label(id)+' · '+w[6];
 if(entry.count!==1)return label(id)+' · '+entry.count+' → '+w[0]+': '+label(id)+' '+entry.probe+'=?';
 codes.push(entry.program[0])
 }
 if(cmd.action!==1){
 const c=codes[0];
 return label(cmd.name)+'(x) = '+(c>=1000?'x² + ':'')+Math.floor(c/100)%10+'x + '+c%100+' · 2 B'
 }
 const answer=await ask('/apply '+cmd.x+' '+codes.join(' '));
 if(!/^\d+$/.test(answer))return '0 ≤ x ≤ 100';
 return path.map(label).join(' → ')+' ('+cmd.x+') = '+answer
}
module.exports={handle,words,parse};

