from pathlib import Path
# Tags for event arguments and temporal anchors. A name is never a dictionary entry.
lex={}
def tag(k,line):
 for word in line.lower().split():lex[word]=k
tag(8,"""the a an at on from to in of by if of whom with was had has how many what which who count balance remaining total amount now units tokens coins cards marbles stamps chips tickets points before after
wer wie wo was welcher welche wieviel wieviele viel viele hat hatte haben am zu der die das ein eine den dem von im an für mit sind es aus bei heute morgen gestern stand zahl guthaben münzen münze punkte karten geld euro marken taler steine bons lose sterne perlen äpfel
qual quantos quantas quanto o os as de no na por para com tinha tem saldo fichas pontos moedas
cuánto cuánto cuántas cuántos que qué el un su con tiene tenía en al saldo monedas
quel combien le la les au du de à chez des avait il elle son ses a solde jetons pièces points
quale quanto quanto quanti quante di con un ha aveva del per il lo da al saldo monete gettoni""")
tag(1,"""get got gets receive received receives collect collects collected accept accepts accepted take takes took borrow borrows borrowed win wins won earn earned gain gained found added earns gains finds keep keeps kept recovered claimed collected acquired inherited bought buys obtain obtained regains regains pick picks
bekam bekommt erhält erhielt nahm nimmt nimmt leiht gewann findet gewann verdient kaufte holte sammelte kriegt bekam bekommt empfängt empfing holt erwarb sicherte
recebe recebeu ganhou ganha achou pegou pega tomou comprou obteve recolheu aceitou cobra cobrou herdou
recibe recibió ganó gana encontró obtuvo tomó aceptó compra compró recoge recogió recogía cobró consiguió adquirió
reçoit reçu reçut prend pris prit emprunte gagne gagné trouve trouvé accepte accepté récupère récupéré achète acheté obtient obtenu
riceve ricevette ricevuto ottiene avuto prende prese preso vince guadagna guadagnò vinto compra comprato trova trovato riscosse riscuote ritira accetta accettò""")
tag(2,"""gives gave give hands hand handed passes pass passed sends send sent pays paid lends lent donates donated gifts gifted brings brought transfers transferred awards awarded offers offered shares shared forwards forwarded gives delivers delivered posts posted hands returns returned provides provided loans loaned leaves left sells sold spends spent lost loses drops dropped distributes distributed mails mailed grants granted ships shipped trades traded
gibt gab übergibt übergab sendet sendete sandte schickt schickte schenkt schenkte zahlt zahlte bezahlt bezahlte überweist überwies reicht reichte überträgt übertrug gibt verteilt verteilte brachte bringt spendet spendete verleiht lieh überlässt überließ liefert lieferte verlor verliert verbrauchte gab verkauft verkaufte
dá deu entrega entregou passa passou envia enviou manda mandou paga pagou oferece ofereceu empresta emprestou doou doa cedeu cede repassa repassou transfere transferiu vendeu vende gasta gastou perdeu perde devolveu devolve
da dio entrega entregó pasa pasó envía envió manda mandó paga pagó ofrece ofreció presta prestó donó dona cedió cede transfiere transfirió vende vendió gasta gastó pierde perdió devuelve devolvió regaló regala reparte repartió
donne donné donna offre offert passe passé adresse adressé envoie envoyé verse versé paie paye payé prête prêté cède cédé remet remit remis transfère transféré apporte apporté rend rendu distribue distribué perd perdu dépense dépensé vend vendu
dà diede dato consegna consegnato consegnò passa passò passato invia inviò inviato manda mandò mandato paga pagò pagato presta prestò prestato dona donò donato cede cedette ceduto trasferisce trasferì trasferito offre regalò regala regalato spende speso perse perde perso restituisce restituito""")
tag(3,"""start starts started starting initial initially opening opened originally original beginning began begins begin morning dawn yesterday before earlier first prior
start startet anfang anfangs anfangsstand anfangsguthaben anfänglich begann beginnt ursprünglich morgens vorher zuerst früher beginn
começo começou inicia começou começa início inicial inicialmente antes manhã tinha primeiro
empezó empieza comenzó comienza inicio principio inicial originalmente antes primero mañana
début départ initial initiale initialement commence commencé avant matin premier première
inizio inizia iniziò iniziale inizialmente partenza prima mattina primo""")
tag(4,"""end ends ended ending finishes finished finish final finally closing closed afterwards afterward after later last now today evening dusk tonight left
ende endet endete endstand schluss zuletzt nun jetzt nach danach später abends übrig schließlich
fim termina terminou final depois agora noite último última
fin termina terminó acaba acabó final después ahora noche último última
fin finit termine terminé final finale après ensuite maintenant soir dernier dernière
fine finisce finì termina terminò finale dopo ora adesso sera ultimo ultima""")
# Relative order inside the story. May also mark endpoints at the question.
tag(5,"""first firstly earlier previously before beforehand originally prior initially initially then-first
zuerst zuvor vorher davor früher zunächst erst erste vorherige anfangs
primeiro primeiramente antes anteriormente cedo inicial
primero antes previamente temprano anterior
premier première premièrement avant auparavant précédemment initialement abord tôt
prima primo precedentemente inizialmente dapprima""")
tag(6,"""then next later second secondly last lastly finally afterward afterwards after subsequently
dann danach später anschließend zuletzt letzte letzten zweite zuletzt schließlich nachher darauf
depois depois então seguida logo último última segundo tarde
luego después tarde entonces último última segundo finalmente
puis ensuite après dernier dernière enfin deuxième second tard
poi dopo infine successivamente tardi secondo ultimo ultima""")
tag(7,"""never not no neither neither senza non nunca jamais pas sans nicht kein keine sem sin didn't""")
tag(9,"""from von aus de da do depuis dal dalla del""")
tag(8,'no totale mehr wie viele que tinha mais más plus più pkt juwel juwelen chips wert münzen anzahl por pronto cuando quelle quel mit por')
tag(5,'early früh mattino presto zuvor zunächst zuvor')
tag(6,'após danach')
tag(1,'coletou toma collecté ritirato verdiente fand gewinnt halló touché guadagnato')
tag(2,'forfeited büßte deixou cédé')
b=bytearray()
for word,k in lex.items():
 x=word.encode();assert len(x)<=30
 b.extend(bytes([k,len(x)])+x.ljust(30,b'\0'))
Path('events.bin').write_bytes(b)
print(len(lex))
