"""Project-scoped, append-only revision history on an existing Infinite Cortex.

The expected revision is checked inside the write transaction. Handles are
local consistency checks, not authentication or protection against DB edits.
"""
from contextlib import closing
import hashlib
import json
from datetime import datetime, timezone


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(body):
    return hashlib.sha256(body).hexdigest()


class Revisions:
    def __init__(self, cortex, project):
        if not isinstance(project, str) or not project.isascii() or not project.isalnum():
            raise ValueError("Use an alphanumeric project ID")
        self.db = cortex
        self.project = project
        with closing(self.db._conn()) as conn, conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS revision_objects (
                    project TEXT, id TEXT, body BLOB NOT NULL, PRIMARY KEY(project,id)
                );
                CREATE TABLE IF NOT EXISTS revision_log (
                    project TEXT, epoch INTEGER, head TEXT, event BLOB, receipt TEXT,
                    PRIMARY KEY(project,epoch)
                );
            """)

    def _last(self, conn):
        row = conn.execute(
            "SELECT epoch, head, receipt FROM revision_log WHERE project=? ORDER BY epoch DESC LIMIT 1",
            (self.project,)).fetchone()
        return tuple(row) if row else (0, "", "")

    def state(self):
        with closing(self.db._conn()) as conn:
            return self._last(conn)[:2]

    def _load(self, conn, head):
        if not head:
            return None
        row = conn.execute("SELECT body FROM revision_objects WHERE project=? AND id=?",
                           (self.project, head)).fetchone()
        if not row or digest(row[0]) != head:
            raise ValueError("Missing or altered revision")
        record = json.loads(row[0])
        if record["project"] != self.project:
            raise ValueError("Wrong project")
        return record

    def current(self):
        with closing(self.db._conn()) as conn:
            record = self._load(conn, self._last(conn)[1])
            return record["data"] if record else None

    def apply(self, expected, data, *, approved=False):
        if not isinstance(data, dict):
            raise TypeError("Expected a JSON object")
        return self._change(expected, data, approved)

    def undo(self, expected, *, approved=False):
        return self._change(expected, None, approved)

    def _change(self, expected, data, approved):
        if approved is not True:
            raise PermissionError("Preview only")
        with closing(self.db._conn()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            epoch, head, previous = self._last(conn)
            if expected != (epoch, head):
                raise ValueError("Stale revision")
            current = self._load(conn, head)
            if data is None:
                if not current:
                    raise ValueError("No parent revision")
                new = current["parent"]
            else:
                body = encode(dict(project=self.project, parent=head, data=data))
                if len(body) > 65536:
                    raise ValueError("Keep training files outside Cortex")
                new = digest(body)
                conn.execute("INSERT OR IGNORE INTO revision_objects VALUES(?,?,?)",
                             (self.project, new, body))
            self._load(conn, new)
            event = encode(dict(project=self.project, epoch=epoch+1, head=new, parent=head,
                                action="undo" if data is None else "apply", previous=previous,
                                utc=datetime.now(timezone.utc).isoformat()))
            conn.execute("INSERT INTO revision_log VALUES(?,?,?,?,?)",
                         (self.project, epoch+1, new, event, digest(event)))
            return epoch+1, new

    def verify(self):
        previous = parent = ""
        count = 0
        with closing(self.db._conn()) as conn:
            rows = conn.execute(
                "SELECT epoch,head,event,receipt FROM revision_log WHERE project=? ORDER BY epoch",
                (self.project,))
            for epoch, head, body, receipt in rows:
                event = json.loads(body)
                count += 1
                if (digest(body) != receipt or event["previous"] != previous or
                        event["project"] != self.project or event["epoch"] != epoch or
                        epoch != count or event["head"] != head or event["parent"] != parent):
                    raise ValueError("Inconsistent event")
                obj = self._load(conn, head)
                if event["action"] == "undo":
                    if not parent or self._load(conn, parent)["parent"] != head:
                        raise ValueError("Invalid undo")
                elif event["action"] != "apply" or not obj or obj["parent"] != parent:
                    raise ValueError("Invalid parent")
                previous, parent = receipt, head
        return count
