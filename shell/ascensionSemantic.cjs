'use strict';
const lex=require('./semanticWords.cjs');
const keys=['name','project','color','drink'];
const correction=/^(?:actually|correction|instead|eigentlich|korrektur|na verdade|thực ra|en fait|en realidad|in realtà|eigenlijk|właściwie|на самом деле|aslında|في الواقع|למעשה|दरअसल|実は|사실|其实|faktisk|βασικά|oikeastaan|sebenarnya|egentlig|kwa kweli|จริงๆ แล้ว)[,،，、: ]+\s*/iu;
const unsafe=/(?:^|[\s-])(?:not|no|never|unknown|maybe|probably|possibly|if|what|who|nothing|perhaps|either|probably|always|going|working|something|it|this|that|private|secret|your|my|someone|none|unsure|nicht|kein|keine|vielleicht|não|talvez|không|pas|peut-être|non|nein|forse|niet|misschien|nie|не|нет|может|değil|belki|لا|ليس|ربما|לא|אולי|नहीं|शायद|아니|ikke|måske|δεν|ίσως|ei|ehkä|tidak|mungkin|kanskje|inte|kanske|si|labda)(?:$|[\s-])|不是|也许|可能|かも|ではな|じゃな|ไม่|อาจ|อะไร|吗|ですか|でしょう|かな|かしら|아마|인가요/iu;
function cleanLabel(s,isName){
 if(unsafe.test(s)||s.length>64||!s)return false;
 const pieces=s.split(' ');
 return pieces.length<=(isName?2:3)&&pieces.every((p,i)=>{
 if(!isName&&i>0&&/^\d{1,4}$/.test(p))return true;
 return /^[\p{Lu}\p{Lt}\p{Lo}][\p{M}\p{L}'-]{0,31}$/u.test(p)
 })
}
function paraphrase(s){
 if(/^(?:what is my (?:favorite color|name|project)|was ist meine lieblingsfarbe)$/iu.test(s))return s;
 // Restrict writes to complete clauses, including reverse word order.
 const alias=s.match(/^(?:(?:my )?(?:friends|colleagues|coworkers|teammates|people|family|everyone) (?:usually )?calls? me|you (?:can|may) call me|i (?:usually )?go by(?: the name)?|please call me|i prefer to be called) (.+)$/iu);
 if(alias)return 'call me '+alias[1];
 const p=s.match(/^(?:(?:lately|currently|right now|these days|for work|at the moment),? )?(?:my (?:(?:current|main|latest|new|primary|next) )?project (?:is|has been|is named|is called)|i(?:'m| am) (?:(?:currently|now|mainly) )?(?:working on|building|developing|working on the project)) (.+)$/iu);
 if(p)return 'my project is '+p[1];
 const c=s.match(/^([a-z]+) is (?:still |now )?my (?:absolute )?(?:favou?rite colou?r|colou?r of choice)$/i);
 if(c&&/^(?:red|green|blue|yellow|orange|white|purple|black)$/i.test(c[1]))return 'my favorite color is '+c[1];
 const d=s.match(/^([a-z]+) is (?:still |now )?my (?:usual|preferred|go-to|favou?rite) (?:drink|beverage)$/i);
 if(d)return 'i prefer '+d[1];
 return s.replace(/^(?:the )?colou?r i (?:like (?:best|most)|always come back to|love most) is /i,'my favorite color is ')
 .replace(/^my (?:absolute |current |new )?(?:favou?rite colou?r|colou?r of choice) is /i,'my favorite color is ')
 .replace(/^i (?:really )?like ([a-z]+) (?:the )?(?:best|most) (?:of all (?:the )?colou?rs|as a colou?r)$/i,'my favorite color is $1')
 .replace(/^(?:(?:most mornings|every morning|usually|at breakfast|in the morning),? )?i (?:usually |always |generally )?(?:choose|drink|prefer|pick|go for) (tea|coffee)(?: (?:over|to|instead of) (?:tea|coffee))?$/i,'i prefer $1')
 .replace(/^my (?:usual|preferred|morning) (?:beverage|drink) is /i,'i prefer ')
 .replace(/^what(?:'s| is) (?:my )?(?:preferred|usual|go-to) (?:beverage|drink)$/i,'what do i prefer to drink')
 .replace(/^which (?:project am i working on|project am i building)$/i,'what am i working on')
 .replace(/^what (?:do you call me|should you call me)$/i,'what is my name')
 .replace(/^du kannst mich (.+) nennen$/iu,'nenn mich $1')
 .replace(/^(rot|gelb|grün|blau|schwarz|weiß|lila|orange) ist meine lieblingsfarbe$/iu,'meine lieblingsfarbe ist $1')
 .replace(/^ich mag (.+) am liebsten$/iu,'ich trinke lieber $1')
 .replace(/^mon projet s'appelle /iu,'mon projet est ')
 .replace(/^tu peux m'appeler /iu,'appelle-moi ')
 .replace(/^puedes llamarme /iu,'llámame ')
 .replace(/^pode me chamar de /iu,'meu nome é ')
 .replace(/^puoi chiamarmi /iu,'chiamami ')
 .replace(/^je mag me (.+) noemen$/iu,'noem me $1')
 .replace(/^możesz mówić do mnie /iu,'mów mi ')
 .replace(/^можешь звать меня /iu,'зови меня ')
 .replace(/^bana (.+) diyebilirsin$/iu,'bana şöyle de $1')
 .replace(/^يمكنك أن تناديني /u,'نادني ')
 .replace(/^אפשר לקרוא לי /u,'קוראים לי ')
 .replace(/^आप मुझे (.+) बुला सकते हैं$/u,'मुझे बुलाओ $1')
 .replace(/^(.+)と呼んでください$/u,'呼び名は$1')
 .replace(/^저를 (.+)라고 불러 주세요$/u,'저를 이렇게 불러요 $1')
 .replace(/^你可以叫我/u,'我叫')
 .replace(/^du kan kalde mig /iu,'kald mig ')
 .replace(/^μπορείς να με λες /iu,'λέγε με ')
 .replace(/^voit kutsua minua nimellä /iu,'kutsu minua ')
 .replace(/^awak boleh panggil saya /iu,'panggil saya ')
 .replace(/^du kan kalle meg /iu,'kall meg ')
 .replace(/^du kan kalla mig /iu,'kalla mig ')
 .replace(/^unaweza kuniita /iu,'niite ')
 .replace(/^เรียกฉันว่า(.+)ได้นะ$/u,'เรียกฉันว่า$1')
 .replace(/^bạn có thể gọi tôi là /iu,'gọi tôi là ')
}
function normalize(input){
 return input.normalize('NFC').trim().replace(/[’]/g,"'").replace(/\s+/g,' ')
 .replace(/^[¿¡]/,'').replace(/[.!?。？！؟।\s]+$/u,'')
 .replace(correction,'').replace(/^(?:hey|hi|hello|hallo|bonjour|hola),?\s+/i,'')
 .replace(/^mein name ist /i,'ich heiße ').replace(/^my name's /i,'my name is ')
 .replace(/^i am working on /i,"i'm working on ").replace(/^my current project is /i,'my project is ')
 .replace(/^what's /i,'what is ').replace(/^what project am i working on$/i,'what am i working on')
 .replace(/^i(?:'m| am) currently working on /i,"i'm working on ")
 .replace(/^my favou?rite colou?r (?:is now|is|has changed to) /i,'my favorite color is ')
 .replace(/^what is my favou?rite colou?r$/i,'what is my favorite color')
 .replace(/^my favou?rite drink is /i,'i prefer ').replace(/^what is my favou?rite drink$/i,'what do i prefer to drink')
 .replace(/^i (?:now prefer|prefer drinking|like drinking) /i,'i prefer ')
 .replace(/^ich bevorzuge /i,'ich trinke lieber ').replace(/^meine lieblingsfarbe ist jetzt /i,'meine lieblingsfarbe ist ')
 .replace(/^meu projeto se chama /i,'meu projeto é ').replace(/^mi proyecto se llama /i,'mi proyecto es ')
 .replace(/^мой любимый цвет [–—-] /iu,'мой любимый цвет ')
 .replace(/^私の好きな色は何ですか$/u,'私の好きな色は何')
 .replace(/^私の好きな色は(赤|青|緑|黄色|黒|白|紫|オレンジ)$/u,'私の好きな色は$1です')
 .replace(/^私の名前は何ですか$/u,'私の名前は何')
 .replace(/^我的名字是什么$/u,'我叫什么名字')
 .replace(/^我最喜欢的颜色是什么$/u,'我最喜欢什么颜色')
 .replace(/^i go by /i,'call me ').replace(/^i'm called /i,'my name is ')
 .replace(/^i like (tea|coffee) (?:best|better)$/i,'i prefer $1')
 .replace(/^my go-to drink is /i,'i prefer ').replace(/^i prefer (tea|coffee) (?:to|over) (?:tea|coffee)$/i,'i prefer $1')
 .replace(/^what colou?r do i like (?:best|most)$/i,'what is my favorite color')
 .replace(/^what do i (?:like to drink|usually drink)$/i,'what do i prefer to drink')
 .replace(/^i(?:'m| am) building /i,"i'm working on ")
 .replace(/^what(?:'s| is) my current project$/i,'what is my project')
 .replace(/^my project is (?:now |called )/i,'my project is ')
 .replace(/^ich arbeite gerade an /i,'ich arbeite an ')
 .replace(/^je suis en train de travailler sur /i,'je travaille sur ')
 .replace(/^mi color preferido es /i,'mi color favorito es ')
 .replace(/^qual é minha cor favorita$/i,'qual é a minha cor favorita')
}
module.exports=async function semantic(ask,input,notes,commit,paused){
 if(!input||input.startsWith('/')||input.length>256||/[\r\n\0]/.test(input))return;
 const original=paraphrase(normalize(input));
 if(!original)return;
 const q=original.toLowerCase().replaceAll('i\u0307','i');
 const line=await ask('/sem '+q);
 if(!/^\d+,\d+,\d+$/.test(line))return;
 const [id,start,end]=line.split(',').map(Number);
 if(id>=400)return;
 const locale=Math.floor(id/16),i=id%16;
 const slot=i<5?0:i<10?1:i<13?2:3;
 const k=keys[slot],L=lex[locale],v=notes.get(k);
 const erase=[2,7,11,14].includes(i);
 if(!erase&&end&&paused)return L[3];
 if(!erase&&!end){
 if(!v)return L[3];
 if(slot>=2){
 const j=lex[0][slot-2].indexOf(v);
 if(j>=0)return L[slot-2][j]
 }
 return slot===0?v:'    '+v
 }
 if(/[?？؟¿"“”«»「」『』<>]/u.test(input))return L[3];
 if(erase){
 notes.delete(k);commit();return L[4]
 }
 const raw=Buffer.from(q);
 const head=raw.subarray(0,start).toString().length,tail=raw.subarray(end).toString().length;
 if(original.length!==q.length)return L[3];
 let value=original.slice(head,original.length-tail).trim();
 if(slot===0){
 if(locale===14)value=value.replace(/です$/u,'');
 if(locale===15)value=value.replace(/입니다$/u,'');
 }
 if(slot<2){
 if(!cleanLabel(value,slot===0))return L[3];
 }else{
 const index=L[slot-2].indexOf(value.toLowerCase().replace(/^(?:le |la |el |il |o |a )/,''));
 if(index<0)return L[3];
 value=lex[0][slot-2][index]
 }
 notes.set(k,value);commit();
 return L[2]+' · '+(slot<2?value:L[slot-2][lex[0][slot-2].indexOf(value)])
}

