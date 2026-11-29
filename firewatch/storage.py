import sqlite3
from datetime import datetime, timezone


class EventStore:
    def __init__(self, root):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / "events.db"
        with self.connect() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                source TEXT NOT NULL, mode TEXT NOT NULL, labels TEXT NOT NULL,
                score REAL NOT NULL, media_seconds REAL NOT NULL,
                snapshot TEXT NOT NULL, review TEXT NOT NULL DEFAULT 'new',
                note TEXT NOT NULL DEFAULT '', reviewed_at TEXT)''')
            self._ensure_columns(db)

    @staticmethod
    def _ensure_columns(db):
        existing = {row[1] for row in db.execute('PRAGMA table_info(events)')}
        migrations = (
            ('risk_level', "TEXT NOT NULL DEFAULT 'LOW'"),
            ('lat', 'REAL'),
            ('lon', 'REAL'),
            ('uav_lat', 'REAL'),
            ('uav_lon', 'REAL'),
            ('uav_alt', 'REAL'),
            ('area_pct', 'REAL NOT NULL DEFAULT 0.0'),
        )
        for col, col_def in migrations:
            if col not in existing:
                db.execute(f'ALTER TABLE events ADD COLUMN {col} {col_def}')

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add(self, source, mode, labels, score, media_seconds, snapshot, *,
            risk_level='LOW', lat=None, lon=None, uav_lat=None, uav_lon=None, uav_alt=None, area_pct=0.0):
        with self.connect() as db:
            cur = db.execute('''INSERT INTO events
                (created_at,source,mode,labels,score,media_seconds,snapshot,
                 risk_level,lat,lon,uav_lat,uav_lon,uav_alt,area_pct)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                (datetime.now(timezone.utc).isoformat(), source, mode, labels,
                 score, media_seconds, snapshot, risk_level, lat, lon, uav_lat, uav_lon, uav_alt, area_pct))
            return cur.lastrowid

    def list(self, limit=200):
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT * FROM events ORDER BY id DESC LIMIT ?', (limit,))]

    def review(self, event_id, review, note):
        if review not in {'confirmed', 'false_alarm', 'new'}:
            raise ValueError('Trạng thái xác nhận không hợp lệ.')
        with self.connect() as db:
            cursor = db.execute('UPDATE events SET review=?,note=?,reviewed_at=? WHERE id=?',
                                (review, note[:1000], datetime.now(timezone.utc).isoformat(), event_id))
            return cursor.rowcount > 0
