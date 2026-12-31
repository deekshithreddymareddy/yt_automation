"""Single-owner SQLite storage, migrations, atomic quota reservations and deletion."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version > 1:
                raise RuntimeError('SEO database is newer than this application; do not downgrade it.')
            if version < 1:
                sql = (Path(__file__).parent / 'migrations/001_initial.sql').read_text(encoding='utf-8')
                db.executescript('BEGIN IMMEDIATE;\n' + sql + '\nPRAGMA user_version=1;\nCOMMIT;')
        self.prune()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def prune(self):
        cutoff = (datetime.now(timezone.utc)-timedelta(days=30)).isoformat()
        with self.connect() as db:
            db.execute('DELETE FROM history WHERE created_at < ?', (cutoff,))
            db.execute('DELETE FROM usage WHERE day < ?', (cutoff[:10],))

    def save_history(self, action, topic, payload):
        self.prune()
        identifier = uuid4().hex
        with self.connect() as db:
            db.execute('INSERT INTO history VALUES (?,?,?,?,?)',
                       (identifier, action, topic, json.dumps(payload, ensure_ascii=False), now()))
            db.execute('DELETE FROM history WHERE id NOT IN (SELECT id FROM history ORDER BY created_at DESC LIMIT 100)')
        return identifier

    def history(self):
        self.prune()
        with self.connect() as db:
            return [dict(row) for row in db.execute('SELECT id,action,topic,created_at FROM history ORDER BY created_at DESC')]

    def history_item(self, identifier):
        self.prune()
        with self.connect() as db:
            row = db.execute('SELECT payload FROM history WHERE id=?', (identifier,)).fetchone()
        return json.loads(row['payload']) if row else None

    def save_project(self, project, identifier=None):
        stamp = now()
        payload = json.dumps(project, ensure_ascii=False)
        with self.connect() as db:
            if identifier:
                updated = db.execute('UPDATE projects SET name=?,payload=?,updated_at=? WHERE id=?',
                                     (project['name'], payload, stamp, identifier))
                if not updated.rowcount:
                    return None
            else:
                identifier = uuid4().hex
                db.execute('INSERT INTO projects VALUES (?,?,?,?,?)', (identifier, project['name'], payload, stamp, stamp))
        return {'id': identifier, 'name': project['name'], 'updated_at': stamp}

    def projects(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute('SELECT id,name,created_at,updated_at FROM projects ORDER BY updated_at DESC')]

    def project(self, identifier):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM projects WHERE id=?', (identifier,)).fetchone()
        return json.loads(row['payload']) if row else None

    def delete(self, kind, identifier=None):
        if kind not in ('projects', 'history', 'feedback'):
            raise ValueError('Unknown storage collection.')
        with self.connect() as db:
            if identifier:
                db.execute(f'DELETE FROM {kind} WHERE id=?', (identifier,))
            else:
                db.execute(f'DELETE FROM {kind}')

    def reserve(self, service, limit):
        # Account for every attempted external call, including failures.
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            day = now()[:10]
            row = db.execute('SELECT calls FROM usage WHERE day=? AND service=?', (day, service)).fetchone()
            if row and row['calls'] >= limit:
                return False
            db.execute('INSERT INTO usage(day,service,calls) VALUES(?,?,1) '
                       'ON CONFLICT(day,service) DO UPDATE SET calls=calls+1', (day, service))
        return True

    def record(self, service, seconds, failed=False):
        with self.connect() as db:
            db.execute('INSERT INTO usage VALUES(?,?,1,?,?) ON CONFLICT(day,service) DO UPDATE SET '
                       'calls=calls+1, failures=failures+excluded.failures, seconds=seconds+excluded.seconds',
                       (now()[:10], service, int(failed), seconds))

    def usage(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute('SELECT * FROM usage ORDER BY day DESC,service')]

    def feedback(self, item):
        with self.connect() as db:
            if not db.execute('SELECT 1 FROM projects WHERE id=?', (item['project_id'],)).fetchone():
                return None
            identifier = uuid4().hex
            db.execute('INSERT INTO feedback VALUES(?,?,?,?,?,?,?)',
                       (identifier, item['project_id'], item['component'], item['rating'], item['note'],
                        int(item['consent_to_personalization']), now()))
        return {'id': identifier, 'used_for_training': False}
