'use strict';
const languages=`@ is a kind of %|@ is part of %|@ is the ~ of %|who is the ~ of %|forget everything about @|yes|no|Save locally|Saved|Unknown|Cycle|Forgotten
@ ist eine Art von %|@ ist Teil von %|@ ist der ~ von %|wer ist der ~ von %|vergiss alles über @|ja|nein|Lokal speichern|Gespeichert|Unbekannt|Zyklus|Vergessen
@ é um tipo de %|@ faz parte de %|@ é o ~ de %|quem é o ~ de %|esqueça tudo sobre @|sim|não|Salvar localmente|Salvo|Desconhecido|Ciclo|Esquecido
@ là một loại %|@ là một phần của %|@ là ~ của %|ai là ~ của %|quên mọi thứ về @|có|không|Lưu trên máy|Đã lưu|Chưa biết|Vòng lặp|Đã quên
@ est un type de %|@ fait partie de %|@ est le ~ de %|qui est le ~ de %|oublie tout sur @|oui|non|Enregistrer en local|Enregistré|Inconnu|Cycle|Oublié
@ es un tipo de %|@ forma parte de %|@ es el ~ de %|quién es el ~ de %|olvida todo sobre @|sí|no|Guardar localmente|Guardado|Desconocido|Ciclo|Olvidado
@ è un tipo di %|@ fa parte di %|@ è il ~ di %|chi è il ~ di %|dimentica tutto su @|sì|no|Salvare in locale|Salvato|Sconosciuto|Ciclo|Dimenticato
@ is een soort %|@ is onderdeel van %|@ is de ~ van %|wie is de ~ van %|vergeet alles over @|ja|nee|Lokaal opslaan|Opgeslagen|Onbekend|Cyclus|Vergeten
@ to rodzaj %|@ jest częścią %|@ to ~ dla %|kto to ~ dla %|zapomnij wszystko o @|tak|nie|Zapisać lokalnie|Zapisano|Nie wiadomo|Cykl|Usunięto
@ это вид %|@ это часть %|@ это ~ для %|кто ~ для %|забудь всё о @|да|нет|Сохранить локально|Сохранено|Неизвестно|Цикл|Забыто
@ bir % türüdür|@ bir % parçasıdır|@, % için ~|% için ~ kim|@ hakkında her şeyi unut|evet|hayır|Yerel olarak kaydet|Kaydedildi|Bilinmiyor|Döngü|Unutuldu
@ نوع من %|@ جزء من %|@ هو ~ لـ %|من هو ~ لـ %|انس كل شيء عن @|نعم|لا|حفظ محلي|تم الحفظ|غير معروف|حلقة|تم النسيان
@ הוא סוג של %|@ הוא חלק מ%|@ הוא ~ של %|מי הוא ~ של %|שכח הכל על @|כן|לא|לשמור מקומית|נשמר|לא ידוע|מעגל|נשכח
@ एक प्रकार का % है|@ % का हिस्सा है|@, % का ~ है|% का ~ कौन है|@ के बारे में सब भूल जाओ|हाँ|नहीं|स्थानीय रूप से सहेजें|सहेजा गया|अज्ञात|चक्र|भूल गया
@は%の一種です|@は%の一部です|@は%の~です|%の~は誰ですか|@のことをすべて忘れて|はい|いいえ|端末に保存しますか|保存しました|不明|循環|忘れました
@는 %의 일종입니다|@는 %의 일부입니다|@는 %의 ~입니다|%의 ~는 누구인가요|@에 대해 모두 잊어줘|네|아니요|기기에 저장할까요|저장됨|모름|순환|잊었어요
@是一种%|@是%的一部分|@是%的~|谁是%的~|忘记关于@的一切|是|否|保存在本机|已保存|未知|循环|已忘记
@ er en type %|@ er en del af %|@ er ~ for %|hvem er ~ for %|glem alt om @|ja|nej|Gem lokalt|Gemt|Ukendt|Cyklus|Glemt
@ είναι είδος %|@ είναι μέρος του %|@ είναι ο ~ του %|ποιος είναι ο ~ του %|ξέχασε τα πάντα για @|ναι|όχι|Αποθήκευση τοπικά|Αποθηκεύτηκε|Άγνωστο|Κύκλος|Ξεχάστηκε
@ on eräänlainen %|@ on osa kokonaisuutta %|@ on kohteen % ~|kuka on kohteen % ~|unohda kaikki aiheesta @|kyllä|ei|Tallenna paikallisesti|Tallennettu|Tuntematon|Kehä|Unohdettu
@ ialah sejenis %|@ ialah sebahagian daripada %|@ ialah ~ untuk %|siapa ~ untuk %|lupakan semua tentang @|ya|tidak|Simpan pada peranti|Disimpan|Tidak diketahui|Kitaran|Dilupakan
@ er en slags %|@ er en del av %|@ er ~ til %|hvem er ~ til %|glem alt du vet om @|ja|nei|Lagre lokalt|Lagret|Ukjent|Syklus|Glemt
@ är en typ av %|@ är en del av %|@ är ~ för %|vem är ~ för %|glöm allt om @|ja|nej|Spara lokalt|Sparat|Okänt|Cykel|Glömt
@ ni aina ya %|@ ni sehemu ya %|@ ni ~ wa %|nani ni ~ wa %|sahau yote kuhusu @|ndiyo|hapana|Hifadhi kwenye kifaa|Imehifadhiwa|Haijulikani|Mzunguko|Imesahaulika
@ เป็นชนิดหนึ่งของ %|@ เป็นส่วนหนึ่งของ %|@ เป็น~ของ%|ใครเป็น~ของ%|ลืมทุกอย่างเกี่ยวกับ @|ใช่|ไม่|บันทึกในเครื่อง|บันทึกแล้ว|ยังไม่ทราบ|วงจร|ลืมแล้ว`.split('\n').map(l=>l.split('|'));
const key=s=>s.normalize('NFC').toLowerCase();
const label=/^[\p{L}\p{N}][\p{L}\p{M}\p{N}_-]{0,39}$/u;
const forms=[];
function template(l,t,s,query=false){
 const ids=[];
 const pattern=s.replace(/[@%~]/g,c=>{ids.push(c);return '([\\p{L}\\p{M}\\p{N}_-]{1,40}?)'});
 forms.push({l,t,query,ids,re:new RegExp('^'+pattern+'$','iu')})
}
for(const [l,w] of languages.entries())for(let i=0;i<5;i++)template(l,i,w[i],i===3);
for(const [l,t,s] of [[0,0,'is @ a kind of %'],[0,1,'is @ part of %'],[1,0,'ist @ eine Art von %'],[1,1,'ist @ Teil von %'],[4,0,'est-ce que @ est un type de %'],[14,0,'@は%の一種ですか'],[14,1,'@は%の一部ですか'],[16,0,'@是一种%吗'],[16,1,'@是%的一部分吗'],[9,0,'@ это вид % ли']])template(l,t,s,true);
for(const [t,s] of [[0,'@ is a type of %'],[0,'@ is a subtype of %'],[0,'@ is an example of %'],[1,'@ belongs inside %'],[2,'@ is the ~ for %'],[3,'who is the ~ for %']])template(0,t,s,t===3);
template(0,0,'is @ a type of %',true);
template(0,0,'is @ a %',true);
template(0,0,'is @ an %',true);
template(0,0,'@ is an %');
template(0,0,'@ is a %');
forms.sort((a,b)=>Number(b.query)-Number(a.query));
function parse(s){
 if(typeof s!=='string'||s.length>200||/[\r\n"<>{}]/u.test(s))return;
 const question=/[?？؟¿]/u.test(s);
 const text=s.normalize('NFC').trim().replace(/^[¿¡]/,'').replace(/[.!?？。؟।！]+$/u,'').replace(/\s+/g,' ');
 for(const {l,t,query,ids,re} of forms){
 const m=re.exec(text);if(!m)continue;
 const get=id=>m[ids.indexOf(id)+1];
 const a=ids.includes('@')?get('@'):'',b=ids.includes('%')?get('%'):'',role=ids.includes('~')?key(get('~')):'';
 if([a,b,role].some(x=>x&&!label.test(x)))return;
 if(t===4&&question)return;
 if(/^(?:I|it|he|she|this|that|you|what|who|there|here|where|something|someone|nobody|nothing)$/iu.test(a))return;
 return {l,t,a,b,role,query:query||question}
 }
}
function valid(rows){
 return Array.isArray(rows)&&rows.length<=448&&rows.every(r=>Array.isArray(r)&&r.length===4&&[0,1,2].includes(r[0])&&r.slice(1).every(x=>typeof x==='string')&&label.test(r[1])&&label.test(r[2])&&(r[0]===2?label.test(r[3]):r[3]===''))
}
const equal=(a,b)=>key(a)===key(b);
const relevant=(rows,r)=>rows.filter(([t,a,b,role])=>t===r.t&&role===r.role);
function preview(r,rows){
 const w=languages[r.l];
 const old=r.t===2?relevant(rows,r).find(e=>equal(e[2],r.b)):null;
 const change=old&&!equal(old[1],r.a)?old[1]+' → ':'';
 return w[7]+'?  '+change+r.a+'  ['+(['kind','part',r.role][r.t])+']  '+r.b+'  ('+w[5]+' / '+w[6]+')'
}
async function trace(ask,edges,from,to){
 const ids=new Map(),names=[];
 const id=x=>{const k=key(x);if(!ids.has(k)){ids.set(k,names.length);names.push(x)}return ids.get(k)};
 const pairs=edges.map(e=>[id(e[1]),id(e[2])]);
 const a=id(from),b=id(to);
 if(names.length>256||pairs.length>448)throw RangeError('graph limit');
 if(a===b)return [from];
 if(!edges.length)return [];
 const raw=await ask('/rel '+[a,b,...pairs.flat()].join(' '));
 if(raw==='?')return [];
 if(!/^\d+(,\d+)+$/.test(raw))throw Error('route');
 const path=raw.split(',').map(Number).reverse();
 const links=new Set(pairs.map(([x,y])=>256*x+y));
 if(path[0]!==a||path.at(-1)!==b||new Set(path).size!==path.length||path.some((x,i)=>!names[x]||(i&&!links.has(256*path[i-1]+x))))throw Error('proof');
 return path.map(i=>names[i])
}
// Learn a two-label expression only with a plain restatement and explicit confirmation.
const tidy=s=>s.normalize('NFC').trim().replace(/[.。!！?？؟]+$/u,'').replace(/\s+/g,' ');
function candidate(r,h,patterns){
 if(!r||r.query||r.t>2||!r.a||!r.b||equal(r.a,r.b)||h.length<2)return;
 const msg=h.at(-2);
 if(msg?.role!=='user'||h.at(-1)?.role!=='assistant'||typeof msg.content!=='string'||msg.content.length>140||/[?¿？؟\n\r]/u.test(msg.content)||parse(msg.content))return;
 const s=tidy(msg.content);
 const left=s.indexOf(r.a),right=s.indexOf(r.b);
 if(left<0||right<0||s.lastIndexOf(r.a)!==left||s.lastIndexOf(r.b)!==right)return;
 const flip=left>right;
 const x=flip?r.b:r.a,y=flip?r.a:r.b,start=Math.min(left,right),end=Math.max(left,right);
 const seg=[s.slice(0,start),s.slice(start+x.length,end),s.slice(end+y.length)];
 if(start+x.length>=end||!seg[1].length||!seg.every(v=>/^[\p{L}\p{M} '’-]{0,36}$/u.test(v))||!/\p{L}/u.test(seg.join('')))return;
 if(/(?:^|\s)(?:no|not|never|maybe|if|nicht|kein|pas|ne|nunca|não|нет|не)(?:\s|$)|不是|没有/u.test(key(s)))return;
 if(patterns.some(p=>key(p.seg.join('|'))===key(seg.join('|')))||patterns.length>=64)return;
 return {seg,flip,l:r.l,t:r.t,role:r.role}
}
function learned(s,list){
 if(typeof s!=='string'||s.length>200||/[\n\r]/.test(s))return;
 const text=tidy(s);
 for(const {seg,flip,l,t,role} of list){
 const [lead,mid,tail]=seg;
 if(!key(text).startsWith(key(lead))||!key(text).endsWith(key(tail)))continue;
 const body=text.slice(lead.length,text.length-tail.length);
 const split=key(body).indexOf(key(mid));
 if(split<1)continue;
 const x=body.slice(0,split),y=body.slice(split+mid.length);
 if(!label.test(x)||!label.test(y))continue;
 return {a:flip?y:x,b:flip?x:y,l,t,role,query:/[?？؟]/.test(s)}
 }
}
function patternHint(p){
 return p?' + '+p.seg[0]+(p.flip?'B':'A')+p.seg[1]+(p.flip?'A':'B')+p.seg[2]:''
}

async function respond(ask,input,history,state,commit){
 const rows=state.links||[];
 if(!valid(rows))throw Error('links');
 const patterns=state.patterns||[];
 const h=Array.isArray(history)?history:[];
 const interpret=s=>parse(s)||learned(s,patterns);
 let r=interpret(input),approved=false,alias=candidate(r,h,patterns);
 if(!r&&Array.isArray(history)&&history.length>=2){
 const prev=history.at(-2),reply=history.at(-1);
 if(prev?.role!=='user'||reply?.role!=='assistant')return;
 const last=interpret(prev.content);if(!last||last.query||last.t===4||typeof reply.content!=='string')return;
 const word=key(input.trim().replace(/[.!。！]+$/u,''));
 if(!languages.some(w=>w[5]===word||w[6]===word))return;
 alias=candidate(last,history.slice(0,-2),patterns);
 if(reply.content.trim().replace(/\s+/g,' ')!==(preview(last,rows)+patternHint(alias)).replace(/\s+/g,' '))return;
 if(languages.some(w=>w[6]===word))return languages[last.l][6]+'.';
 r=last;approved=true
 }
 if(!r)return;
 const {l,t,a,b,role}=r,w=languages[l],unknown=w[9];
 if(t===4){
 state.links=rows.filter(e=>!equal(e[1],a)&&!equal(e[2],a)&&!equal(e[3],a));
 if(state.links.length===rows.length)return unknown;
 commit();return w[11]+' · '+a
 }
 const edges=relevant(rows,t===3?{...r,t:2}:r);
 if(t===3||t===2&&r.query){
 const entry=edges.find(e=>equal(e[2],b));
 return entry&&(!a||equal(entry[1],a))?entry[1]+' ['+role+'] '+entry[2]:unknown
 }
 if(t<2&&r.query){
 if(equal(a,b)||!edges.some(e=>equal(e[1],a))||!edges.some(e=>equal(e[2],b)))return unknown;
 const path=await trace(ask,edges,a,b);
 return path.length?w[5]+' · '+path.join(' → '):unknown
 }
 if(state.notes.has('_paused'))return unknown;
 if(edges.some(e=>equal(e[1],a)&&equal(e[2],b)))return w[8]+' · '+a+' → '+b;
 if(t<2){
 if(new Set([key(a),key(b),...edges.flatMap(e=>[key(e[1]),key(e[2])])]).size>256)return '256 / 256';
 const reversed=await trace(ask,edges,b,a);
 if(reversed.length)return w[10]+' · '+[a,...reversed].join(' → ')
 }
 const next=rows.filter(e=>!(t===2&&e[0]===2&&e[3]===role&&equal(e[2],b)));
 if(next.length>=448)return '448 / 448';
 if(!approved)return preview(r,rows)+patternHint(alias);
 next.push([t,a,b,role]);
 let inferred='';
 if(t<2){
 const left=edges.find(e=>equal(e[2],a)),right=edges.find(e=>equal(e[1],b));
 if(left||right){
 const path=await trace(ask,relevant(next,r),left?.[1]||a,right?.[2]||b);
 if(path.length>2)inferred='\n\n'+path.join(' → ')
 }
 }
 state.links=next;if(alias)state.patterns=[...patterns,alias];commit();return w[8]+' · '+a+' → '+b+inferred
}
module.exports={respond,trace,languages,parse,valid}



