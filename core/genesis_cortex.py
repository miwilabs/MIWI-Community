"""Explicit personal memory for MIWI's local chat. Retrieved notes are quoted data."""
import re
import uuid

def route(body):
    q = str(body.get("prompt") or "").strip()
    if body.get("images") or body.get("use_vision"):
        return None
    if body.get("context_blob"):
        if q.startswith("Answer using ONLY the MIWI Infinite Cortex notes below.") and "\n\nQuestion: " in q:
            return "recall", q.split("\n\nQuestion: ",1)[1]
        return None
    if not body.get("spoken"):
        m = re.fullmatch(r"(?:/remember|remember that|merke dir)[ ,:]+(.+)",q,re.I|re.S)
        if m:return "remember",m[1].strip()
    m = re.fullmatch(r"(?:/recall|recall|what do you remember about|search my notes for|was weißt du noch über|erinnere dich an)[ :]+(.+)",q,re.I|re.S)
    if m:return "recall",m[1].strip()
    return None

def plain(text):
    return re.sub(r"[\[\]<>|`*_#!~\\]", " ", " ".join(text.split()))

def answer(kind,text,db):
    if not text.strip() or len(text.encode())>4096 or "\x00" in text:
        return "Enter a note or search of up to 4096 bytes."
    if kind=="remember":
        title=plain(text.splitlines()[0])[:72].strip() or "Genesis note"
        slug="genesis-"+uuid.uuid4().hex
        page=db.upsert_page(slug=slug,title=title,body_md=text,domain="personal",
                            tags=["genesis","personal"],verified=False)
        return f"Saved in Infinite Cortex as [[{page['slug']}|{title}]]. You can edit or delete it there."
    if kind!="recall":raise ValueError("Unknown memory operation")
    query=text.strip(" ?.")
    stop={"what","did","the","who","where","how","about","from","that","you","my","and","was","is","do","in","for","of","are","ist","ich","die","das","der","und"}
    terms=[w for w in re.findall(r"[^\W_]+",query.lower()) if w not in stop]
    if not terms:return "Give me a name or keyword to look up in Infinite Cortex."
    if query in ("recent","unverified"):
        pages=[p for p in db.list_pages() if query=="recent" or not p["verified_at"]][:4]
    elif query.startswith("page ") and re.fullmatch(r"[a-z0-9-]{1,80}",query[5:]):
        page=db.get_page(query[5:])
        pages=[page] if page and not page["archived"] else []
    else:
        hits=db.recall(" ".join(terms),limit=6)
        pages=[p for hit in hits if (p:=db.get_page(hit["slug"])) and not p["archived"]][:3]
    if not pages:return "No matching active Infinite Cortex notes found."
    results=[]
    for p in pages:
        body=p["body_md"] or p["summary"]
        lines=[s.strip() for s in body.splitlines() if s.strip()]
        best=max(lines,key=lambda l:sum(w in l.lower() for w in terms),default=p["summary"])
        pos=min((best.lower().find(w) for w in terms if w in best.lower()),default=0)
        start=max(0,pos-100)
        excerpt=("…" if start else "")+plain(best[start:start+350])+("…" if len(best)>start+350 else "")
        status="Marked verified in Cortex" if p["verified_at"] else "Unverified note"
        results.append(f"[[{p['slug']}|{plain(p['title'])}]] · {status}\n\n{excerpt}")
    return "\n\n".join(results)
