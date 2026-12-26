"""Warm, read-only Infinite Cortex lookup. Each thread owns its SQLite connection."""
import json
import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

_WORDS = re.compile(r"[^\W_]{2,}")


def _terms(text: str) -> set[str]:
    return set(_WORDS.findall(text.lower()))


class CortexIndex:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
        self.db.row_factory = sqlite3.Row
        self.version = None
        self.refresh()

    def close(self) -> None:
        self.db.close()

    def refresh(self) -> None:
        # All writes go through other connections. A concurrent commit during
        # indexing invalidates this snapshot for the following request.
        version = self.db.execute("PRAGMA data_version").fetchone()[0]
        if version == self.version:
            return
        rows = self.db.execute(
            "SELECT slug,title,summary,body_md,claims_json,tags_json FROM pages "
            "WHERE COALESCE(archived,0)=0 ORDER BY updated_at DESC"
        ).fetchall()
        postings = defaultdict(list)
        denominators, titles = [], []
        for i, row in enumerate(rows):
            title = row["title"].lower()
            titles.append(title)
            body = _terms(row["summary"] + " " + row["body_md"])
            denominators.append(math.sqrt(1 + len(body)))
            tags = json.loads(row["tags_json"] or "[]")
            claims = json.loads(row["claims_json"] or "[]")
            for weight, tokens in (
                (4, _terms(title)),
                (2.5, _terms(" ".join(tags))),
                (2, _terms(" ".join(c.get("claim", "") for c in claims))),
                (1, body),
            ):
                for token in tokens:
                    postings[token].append((i, weight))
        self.rows, self.postings = rows, postings
        self.denominators, self.titles, self.version = denominators, titles, version

    def search(self, q: str, top: int = 5) -> list[dict[str, Any]]:
        q = q.lower().strip()
        if not q or top <= 0:
            return []
        self.refresh()
        scores = defaultdict(float)
        for token in _terms(q):
            for i, weight in self.postings.get(token, ()):
                scores[i] += weight
        for i, title in enumerate(self.titles):
            if q in title:
                scores[i] += 5
        # list_pages ranks by raw match weight and recency. Only the score
        # shown to the reader gets normalized by the number of body terms.
        ranked = sorted(scores, key=lambda i: (-scores[i], i))
        return [
            dict(slug=self.rows[i]["slug"], title=self.rows[i]["title"],
                 body_md=self.rows[i]["body_md"],
                 score=round(scores[i] / self.denominators[i], 3))
            for i in ranked[:top]
        ]
