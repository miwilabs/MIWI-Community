from __future__ import annotations

import json
import math
import re
import sqlite3
from contextlib import closing
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .cortex_lookup import CortexIndex


WIKILINK_RE = re.compile(r"\[\[([^\[\]|#]+)(?:[|#][^\[\]]*)?\]\]")
WORD_RE = re.compile(r"[a-z0-9]{2,}")
_FENCED_CODE_RE = re.compile(
    r"(?m)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n[\s\S]*?(?:^[ \t]{0,3}\1[ \t]*$|\Z)"
)
_INLINE_CODE_RE = re.compile(
    r"(?<!`)(`+)(?!`)(?:(?!\n\s*\n)[\s\S])*?(?<!`)\1(?!`)"
)


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower().strip()).strip("-")
    return s[:80] or f"note-{uuid.uuid4().hex[:6]}"


def _strip_markdown_code(text: str) -> str:
    """Strip fenced code blocks and inline backtick code spans before scanning wikilinks."""
    cleaned = _FENCED_CODE_RE.sub(" ", text or "")
    return _INLINE_CODE_RE.sub(" ", cleaned)


def extract_wikilinks(text: str) -> list[str]:
    seen: list[str] = []
    for m in WIKILINK_RE.findall(_strip_markdown_code(text)):
        sl = slugify(m)
        if sl and sl not in seen:
            seen.append(sl)
    return seen


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


class InfiniteCortex:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._local_index = threading.local()
        self._init_db()

    def recall(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Warm local retrieval only. No graph rebuild, model call or verification decision."""
        if not query.strip() or limit <= 0:
            return []
        index = getattr(self._local_index, "index", None)
        if index is None:
            index = self._local_index.index = CortexIndex(self.db_path)
        return index.search(query, limit)

    def close_recall(self) -> None:
        index = getattr(self._local_index, "index", None)
        if index is not None:
            index.close()
            del self._local_index.index

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=10)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def _init_db(self) -> None:
        with self._lock, closing(self._conn()) as con, con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'note',
                    origin TEXT NOT NULL DEFAULT 'manual',
                    raw_text TEXT NOT NULL,
                    compiled INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS pages (
                    slug TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    body_md TEXT NOT NULL DEFAULT '',
                    domain TEXT NOT NULL DEFAULT 'general',
                    tags_json TEXT NOT NULL DEFAULT '[]',
                    claims_json TEXT NOT NULL DEFAULT '[]',
                    links_json TEXT NOT NULL DEFAULT '[]',
                    source_ids_json TEXT NOT NULL DEFAULT '[]',
                    confidence REAL NOT NULL DEFAULT 0.8,
                    verified_at TEXT NOT NULL DEFAULT '',
                    archived INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            cols = {r[1] for r in con.execute("PRAGMA table_info(pages)").fetchall()}
            if "archived" not in cols:
                con.execute("ALTER TABLE pages ADD COLUMN archived INTEGER NOT NULL DEFAULT 0")
        self._refresh_extracted_links()

    def _refresh_extracted_links(self) -> None:
        """Refresh extracted wikilinks from body_md, clearing stale code-span links while preserving programmatic ones."""
        with self._lock, closing(self._conn()) as con, con:
            rows = con.execute("SELECT slug, body_md, links_json FROM pages").fetchall()
            for r in rows:
                body_md = r["body_md"] or ""
                if "[[" not in body_md:
                    continue
                extracted = [sl for sl in extract_wikilinks(body_md) if sl != r["slug"]]
                raw_in_body = {slugify(m) for m in WIKILINK_RE.findall(body_md)}
                stale_code_links = raw_in_body - set(extracted)
                old_links = json.loads(r["links_json"] or "[]")
                preserved = [
                    sl for sl in old_links
                    if sl != r["slug"] and sl not in stale_code_links
                ]
                merged = list(dict.fromkeys(preserved + extracted))
                if merged != old_links:
                    con.execute(
                        "UPDATE pages SET links_json = ? WHERE slug = ?",
                        (json.dumps(merged), r["slug"]),
                    )

    def list_sources(self, uncompiled_only: bool = False) -> list[dict[str, Any]]:
        with self._lock, closing(self._conn()) as con, con:
            sql = "SELECT * FROM sources"
            if uncompiled_only:
                sql += " WHERE compiled = 0"
            sql += " ORDER BY created_at DESC LIMIT 200"
            rows = con.execute(sql).fetchall()
        return [
            {
                "id": r["id"],
                "title": r["title"],
                "kind": r["kind"],
                "origin": r["origin"],
                "raw_text": r["raw_text"],
                "compiled": bool(r["compiled"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def add_source(self, title: str, raw_text: str, kind: str = "note", origin: str = "manual") -> dict[str, Any]:
        sid = uuid.uuid4().hex[:12]
        now = time.time()
        clean_title = (title or "").strip() or " ".join(raw_text.strip().split())[:60] or "Untitled capture"
        with self._lock, closing(self._conn()) as con, con:
            con.execute(
                "INSERT INTO sources (id, title, kind, origin, raw_text, compiled, created_at) VALUES (?, ?, ?, ?, ?, 0, ?)",
                (sid, clean_title, kind or "note", origin or "manual", raw_text.strip(), now),
            )
        return {
            "id": sid,
            "title": clean_title,
            "kind": kind or "note",
            "origin": origin or "manual",
            "raw_text": raw_text.strip(),
            "compiled": False,
            "created_at": now,
        }

    def delete_source(self, source_id: str) -> bool:
        with self._lock, closing(self._conn()) as con, con:
            cur = con.execute("DELETE FROM sources WHERE id = ?", (source_id,))
            return cur.rowcount > 0

    def _infer_source_domain(self, kind: str, origin: str, raw_text: str) -> str:
        k = (kind or "").strip().lower()
        o = (origin or "").strip().lower()
        if k in {"research_paper", "paper", "research"} or any(
            tok in o for tok in ("ai-research-radar", "arxiv.org", "huggingface.co")
        ):
            return "research"
        if k == "code":
            return "engineering"
        if "research" in (raw_text or "").lower()[:200] and k != "note":
            return "research"
        return "general"

    def compile_source_fast(self, source_id: str, domain: str = "general") -> dict[str, Any] | None:
        """Deterministic instant compilation of a raw inbox source into an atomic wiki page."""
        with self._lock, closing(self._conn()) as con, con:
            r = con.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
            if not r:
                return None
            raw = r["raw_text"]
            title = r["title"]
            origin = r["origin"]
            kind = r["kind"]
            slug = slugify(title)
            resolved_domain = (
                domain if domain and domain != "auto" else self._infer_source_domain(kind, origin, raw)
            )
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            content_lines = [
                ln
                for ln in lines
                if not ln.startswith("#")
                and not re.match(r"^[-*•]\s*\*\*(?:Source|URL|Score|Connected)\*\*:", ln, re.I)
            ]
            if content_lines:
                summary = re.sub(r"^[-*•\d.)]+\s*", "", content_lines[0]).strip()[:220]
            elif lines:
                summary = re.sub(r"^[#*\-•\s]+", "", lines[0]).strip()[:220]
            else:
                summary = title
            if not summary:
                summary = title

            # Extract substantive bullet-like or sentence claims with provenance
            claims = []
            candidate_lines = content_lines + [ln for ln in lines if ln not in content_lines]
            for ln in candidate_lines[:10]:
                cleaned = re.sub(r"^[#*\-•\d.)]+\s*", "", ln).strip()
                if len(cleaned) >= 18:
                    claims.append(
                        {
                            "claim": cleaned[:260],
                            "source": origin or title,
                            "date": _now_iso()[:10],
                            "verified": False,
                            "counterexample": "",
                        }
                    )
                if len(claims) >= 4:
                    break
            if not claims:
                claims.append(
                    {
                        "claim": (summary or title)[:260],
                        "source": origin or title,
                        "date": _now_iso()[:10],
                        "verified": False,
                        "counterexample": "",
                    }
                )

            # Auto-link mentions of existing pages + core ecosystem anchors
            existing = con.execute("SELECT slug, title FROM pages").fetchall()
            auto_links = extract_wikilinks(raw)
            low_raw = raw.lower()
            for ex in existing:
                if ex["slug"] != slug and len(ex["title"]) >= 4 and ex["title"].lower() in low_raw:
                    if ex["slug"] not in auto_links:
                        auto_links.append(ex["slug"])

            required_anchors = ["miwi"]
            is_research = resolved_domain in ("research", "Research & Hypotheses") or "radar" in (origin or "").lower() or "research" in (kind or "").lower()
            if is_research:
                required_anchors.append("ai-research-radar")
            for anchor in required_anchors:
                if anchor != slug and anchor not in auto_links:
                    auto_links.append(anchor)

            tags = [t for t in re.findall(r"#([a-zA-Z0-9_-]{2,24})", raw)][:8]
            if kind and kind not in tags:
                tags.append(kind)
            if is_research and "research" not in tags:
                tags.append("research")

            existing_in_body = set(extract_wikilinks(raw))
            display_map = {
                "miwi": "MIWI",
                "ai-research-radar": "AI Research Radar",
            }
            missing_in_body = [sl for sl in auto_links if sl != slug and sl not in existing_in_body]
            body = raw
            if missing_in_body:
                link_line = " · ".join(f"[[{display_map.get(sl, sl)}]]" for sl in missing_in_body[:10])
                body = f"{raw}\n\n---\n**Related:** {link_line}"
            con.execute("UPDATE sources SET compiled = 1 WHERE id = ?", (source_id,))
        return self.upsert_page(
            title=title,
            slug=slug,
            summary=summary,
            body_md=body,
            domain=resolved_domain,
            tags=tags,
            claims=claims,
            source_ids=[source_id],
            extra_links=auto_links,
        )

    def compile_all_uncompiled(self, limit: int = 50, use_llm: bool = False) -> dict[str, Any]:
        """Compile uncompiled raw inbox sources into structured wiki concept pages (CPU-only)."""
        _ = use_llm
        max_items = max(0, int(limit))
        with self._lock, closing(self._conn()) as con, con:
            rows = con.execute(
                "SELECT id FROM sources WHERE compiled = 0 ORDER BY created_at ASC LIMIT ?",
                (max_items,),
            ).fetchall()
        slugs: list[str] = []
        for row in rows:
            page = self.compile_source_fast(row["id"], domain="auto")
            if page and page.get("slug"):
                slugs.append(str(page["slug"]))
        with self._lock, closing(self._conn()) as con, con:
            remaining = int(con.execute("SELECT COUNT(*) FROM sources WHERE compiled = 0").fetchone()[0])
        return {
            "ok": True,
            "compiled_count": len(slugs),
            "slugs": slugs,
            "remaining": remaining,
        }

    # ---------- Compiled Wiki Pages ----------

    @staticmethod
    def _link_targets(row: sqlite3.Row) -> list[str]:
        """Read legacy case variants once, without rewriting notes or inventing targets."""
        targets = json.loads(row["links_json"] or "[]")
        return list(dict.fromkeys(
            item.strip().lower() for item in targets
            if isinstance(item, str) and item.strip() and item.strip().lower() != row["slug"]
        ))

    def _row_to_page(self, r: sqlite3.Row, backlinks: dict[str, list[str]] | None = None) -> dict[str, Any]:
        slug = r["slug"]
        return {
            "slug": slug,
            "title": r["title"],
            "summary": r["summary"],
            "body_md": r["body_md"],
            "domain": r["domain"],
            "tags": json.loads(r["tags_json"] or "[]"),
            "claims": json.loads(r["claims_json"] or "[]"),
            "links": self._link_targets(r),
            "backlinks": (backlinks or {}).get(slug, []),
            "source_ids": json.loads(r["source_ids_json"] or "[]"),
            "confidence": r["confidence"],
            "verified_at": r["verified_at"],
            "archived": bool(r["archived"]) if "archived" in r.keys() else False,
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }

    def _compute_backlinks(self, rows: list[sqlite3.Row]) -> dict[str, list[str]]:
        bl: dict[str, list[str]] = {}
        for r in rows:
            src = r["slug"]
            for tgt in self._link_targets(r):
                if tgt != src:
                    bl.setdefault(tgt, [])
                    if src not in bl[tgt]:
                        bl[tgt].append(src)
        return bl

    def list_pages(self, q: str = "", domain: str = "", tag: str = "", include_archived: bool = False) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        with self._lock, closing(self._conn()) as con, con:
            sql = "SELECT * FROM pages" + ("" if include_archived else " WHERE COALESCE(archived, 0) = 0") + " ORDER BY updated_at DESC"
            rows = con.execute(sql).fetchall()
        backlinks = self._compute_backlinks(rows)
        pages = [self._row_to_page(r, backlinks) for r in rows]
        if domain and domain != "all":
            pages = [p for p in pages if p["domain"].lower() == domain.lower()]
        if tag:
            tl = tag.lower()
            pages = [p for p in pages if any(t.lower() == tl for t in p["tags"])]
        if q.strip():
            q_words = set(WORD_RE.findall(q.lower()))
            scored: list[tuple[float, dict[str, Any]]] = []
            for p in pages:
                title_w = set(WORD_RE.findall(p["title"].lower()))
                tag_w = set(WORD_RE.findall(" ".join(p["tags"]).lower()))
                body_w = set(WORD_RE.findall((p["summary"] + " " + p["body_md"]).lower()))
                claim_w = set(WORD_RE.findall(" ".join(c.get("claim", "") for c in p["claims"]).lower()))
                score = (
                    4.0 * len(q_words & title_w)
                    + 2.5 * len(q_words & tag_w)
                    + 2.0 * len(q_words & claim_w)
                    + 1.0 * len(q_words & body_w)
                )
                if q.lower().strip() in p["title"].lower():
                    score += 5.0
                if score > 0:
                    p["score"] = round(score / max(1.0, math.sqrt(len(body_w) + 1)), 3)
                    scored.append((score, p))
            scored.sort(key=lambda x: x[0], reverse=True)
            pages = [p for _, p in scored]
        _ = (time.perf_counter() - t0) * 1000.0
        return pages

    def get_page(self, slug: str) -> dict[str, Any] | None:
        with self._lock, closing(self._conn()) as con, con:
            rows = con.execute("SELECT * FROM pages").fetchall()
        backlinks = self._compute_backlinks(rows)
        for r in rows:
            if r["slug"] == slug:
                return self._row_to_page(r, backlinks)
        return None

    def upsert_page(
        self,
        *,
        title: str,
        body_md: str,
        summary: str = "",
        domain: str = "general",
        tags: list[str] | None = None,
        claims: list[dict[str, Any]] | None = None,
        slug: str | None = None,
        source_ids: list[str] | None = None,
        extra_links: list[str] | None = None,
        verified: bool = False,
    ) -> dict[str, Any]:
        clean_title = title.strip() or "Untitled concept"
        clean_slug = slugify(slug or clean_title)
        links = extract_wikilinks(body_md)
        for lk in extra_links or []:
            sl = slugify(lk)
            if sl and sl != clean_slug and sl not in links:
                links.append(sl)
        clean_tags = sorted({t.strip().lower() for t in (tags or []) if t.strip()})
        clean_claims = claims or []
        clean_summary = summary.strip() or (" ".join(body_md.strip().splitlines()[:2])[:220])
        now = time.time()
        verified_at = _now_iso() if verified else ""
        with self._lock, closing(self._conn()) as con, con:
            # Auto-discover links to existing pages mentioned in title/summary/body + anchor model lineage automatically
            haystack = f"{clean_title}\n{clean_summary}\n{body_md}".lower()
            all_existing = con.execute("SELECT slug, title, domain FROM pages ORDER BY updated_at DESC").fetchall()
            existing_slugs = {r["slug"] for r in all_existing}
            for r in all_existing:
                ex_slug = r["slug"]
                ex_title = (r["title"] or "").strip().lower()
                if ex_slug == clean_slug or ex_slug in links:
                    continue
                if (len(ex_title) >= 5 and ex_title in haystack) or (len(ex_slug) >= 6 and ex_slug in haystack):
                    links.append(ex_slug)
                    if len(links) >= 24:
                        break
            if (domain or "general") == "models":
                for anchor in ("miwi-infinite-cortex", "miwi-frontier-1-0"):
                    if anchor in existing_slugs and anchor != clean_slug and anchor not in links:
                        links.append(anchor)
                prev_model = next((r["slug"] for r in all_existing if r["domain"] == "models" and r["slug"] != clean_slug), None)
                if prev_model and prev_model not in links:
                    links.append(prev_model)

            existing = con.execute("SELECT * FROM pages WHERE slug = ?", (clean_slug,)).fetchone()
            if existing:
                old_links = json.loads(existing["links_json"] or "[]")
                links = list(dict.fromkeys([sl for sl in old_links if sl != clean_slug] + links))
                old_sources = json.loads(existing["source_ids_json"] or "[]")
                merged_sources = list(dict.fromkeys(old_sources + (source_ids or [])))
                unchanged = (existing["body_md"] == body_md and existing["title"] == clean_title
                             and existing["summary"] == clean_summary
                             and json.loads(existing["claims_json"] or "[]") == clean_claims)
                v_at = verified_at or (existing["verified_at"] if unchanged else "")
                con.execute(
                    """
                    UPDATE pages
                    SET title = ?, summary = ?, body_md = ?, domain = ?, tags_json = ?, claims_json = ?,
                        links_json = ?, source_ids_json = ?, verified_at = ?, updated_at = ?
                    WHERE slug = ?
                    """,
                    (
                        clean_title,
                        clean_summary,
                        body_md,
                        domain or "general",
                        json.dumps(clean_tags),
                        json.dumps(clean_claims, ensure_ascii=False),
                        json.dumps(links),
                        json.dumps(merged_sources),
                        v_at,
                        now,
                        clean_slug,
                    ),
                )
            else:
                con.execute(
                    """
                    INSERT INTO pages
                    (slug, title, summary, body_md, domain, tags_json, claims_json, links_json, source_ids_json, confidence, verified_at, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0.85, ?, ?, ?)
                    """,
                    (
                        clean_slug,
                        clean_title,
                        clean_summary,
                        body_md,
                        domain or "general",
                        json.dumps(clean_tags),
                        json.dumps(clean_claims, ensure_ascii=False),
                        json.dumps(links),
                        json.dumps(source_ids or []),
                        verified_at,
                        now,
                        now,
                    ),
                )
        return self.get_page(clean_slug) or {"slug": clean_slug, "title": clean_title}

    def delete_page(self, slug: str) -> bool:
        with self._lock, closing(self._conn()) as con, con:
            cur = con.execute("DELETE FROM pages WHERE slug = ?", (slug,))
            return cur.rowcount > 0

    # ---------- Graph, Lint & MiKnows Export ----------

    def graph_snapshot(self) -> dict[str, Any]:
        pages = self.list_pages()
        slug_set = {p["slug"] for p in pages}
        nodes = [
            {
                "id": p["slug"],
                "title": p["title"],
                "label": (p["title"] or "").strip() or p["slug"],
                "domain": p["domain"],
                "degree": len(p["links"]) + len(p["backlinks"]),
                "claims": len(p["claims"]),
                "verified": bool(p["verified_at"]),
            }
            for p in pages
        ]
        edges = []
        seen_edges = set()
        for p in pages:
            for tgt in p["links"]:
                if tgt in slug_set and (p["slug"], tgt) not in seen_edges:
                    seen_edges.add((p["slug"], tgt))
                    edges.append({"source": p["slug"], "target": tgt})
        return {"nodes": nodes, "edges": edges}

    def lint(self) -> dict[str, Any]:
        pages = self.list_pages()
        sources = self.list_sources(uncompiled_only=True)
        slug_set = {p["slug"] for p in pages}
        orphans = [p["slug"] for p in pages if not p["links"] and not p["backlinks"]]
        broken_links: list[dict[str, str]] = []
        unverified_claims: list[dict[str, str]] = []
        counterexamples: list[dict[str, str]] = []
        for p in pages:
            for tgt in p["links"]:
                if tgt not in slug_set:
                    broken_links.append({"from": p["slug"], "missing": tgt})
            for c in p["claims"]:
                if not c.get("verified"):
                    unverified_claims.append({"slug": p["slug"], "title": p["title"], "claim": c.get("claim", "")[:140]})
                if str(c.get("counterexample", "")).strip():
                    counterexamples.append(
                        {
                            "slug": p["slug"],
                            "title": p["title"],
                            "claim": c.get("claim", "")[:120],
                            "counterexample": str(c.get("counterexample", ""))[:140],
                        }
                    )
        return {
            "total_pages": len(pages),
            "uncompiled_sources": len(sources),
            "orphans": orphans,
            "broken_links": broken_links,
            "unverified_claims": unverified_claims,
            "counterexamples": counterexamples,
        }

    def create_missing_pages(self, slugs: list[str] | None = None, domain: str = "general") -> dict[str, Any]:
        """Create stub wiki pages for missing [[wikilink]] targets reported by lint()."""
        self._refresh_extracted_links()
        lint_data = self.lint()
        refs_by_missing: dict[str, list[str]] = {}
        for item in lint_data.get("broken_links", []):
            tgt = item["missing"]
            src = item["from"]
            refs_by_missing.setdefault(tgt, [])
            if src not in refs_by_missing[tgt]:
                refs_by_missing[tgt].append(src)
        allowed = {slugify(s) for s in slugs if str(s).strip()} if slugs is not None else None
        created: list[str] = []
        for missing_slug, refs in refs_by_missing.items():
            if allowed is not None and missing_slug not in allowed:
                continue
            title = missing_slug.replace("-", " ").title()
            ref_list = "\n".join(f"- [[{r}]]" for r in refs)
            self.upsert_page(
                title=title,
                slug=missing_slug,
                summary=f"Concept stub auto-created from {len(refs)} backlink(s): {', '.join(refs[:4])}.",
                body_md=f"## Overview\n\nAuto-created concept page for `{missing_slug}`.\n\n## Referenced By\n{ref_list}\n",
                domain=domain or "general",
                tags=["stub", "auto-created"],
                verified=False,
            )
            created.append(missing_slug)
        return {"ok": True, "created": created, "count": len(created), "total_pages": len(self.list_pages())}

