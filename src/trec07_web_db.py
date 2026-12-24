"""Stockage local des décisions de tri et de leurs corrections."""

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


_ACTIONS = {"boite_reception", "spam", "a_verifier"}
_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY,
    agent_action TEXT NOT NULL CHECK (agent_action IN ('boite_reception', 'spam', 'a_verifier')),
    effective_action TEXT NOT NULL CHECK (effective_action IN ('boite_reception', 'spam', 'a_verifier')),
    mode TEXT NOT NULL CHECK (mode IN ('local', 'openai')),
    duration_ms INTEGER NOT NULL CHECK (duration_ms >= 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS corrections (
    id INTEGER PRIMARY KEY,
    analysis_id INTEGER NOT NULL REFERENCES analyses (id),
    from_action TEXT NOT NULL CHECK (from_action IN ('boite_reception', 'spam', 'a_verifier')),
    to_action TEXT NOT NULL CHECK (to_action IN ('boite_reception', 'spam', 'a_verifier')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS corrections_analysis_id ON corrections (analysis_id);
"""


def _validate_action(action: str) -> None:
    if action not in _ACTIONS:
        raise ValueError(f"Décision de tri inconnue : {action!r}")


class TriageStore:
    """Conserver les décisions et leur historique dans un fichier SQLite."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.executescript(_SCHEMA)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection

    def record_analysis(self, agent_action: str, mode: str, duration_ms: int) -> int:
        """Enregistrer une analyse terminée et retourner son identifiant."""
        _validate_action(agent_action)
        with self._connection() as connection:
            inserted = connection.execute(
                """
                INSERT INTO analyses (agent_action, effective_action, mode, duration_ms)
                VALUES (?, ?, ?, ?)
                """,
                (agent_action, agent_action, mode, duration_ms),
            )
            return inserted.lastrowid

    def correct(self, analysis_id: int, action: str) -> bool:
        """Appliquer une correction si elle change la décision effective."""
        _validate_action(action)
        with self._connection() as connection:
            # Serialize reads of the current decision with the corresponding writes.
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT effective_action FROM analyses WHERE id = ?", (analysis_id,)
            ).fetchone()
            if row is None:
                raise LookupError(f"Analyse introuvable : {analysis_id}")
            if row["effective_action"] == action:
                return False

            connection.execute(
                "UPDATE analyses SET effective_action = ? WHERE id = ?", (action, analysis_id)
            )
            connection.execute(
                """
                INSERT INTO corrections (analysis_id, from_action, to_action)
                VALUES (?, ?, ?)
                """,
                (analysis_id, row["effective_action"], action),
            )
            return True

    def dashboard(self) -> dict:
        """Calculer les totaux selon les décisions effectives.

        corrected_analyses compte les analyses ayant au moins une correction dans
        leur historique, y compris celles revenues à la décision initiale.
        by_day regroupe les décisions effectives par jour UTC d’analyse.
        """
        with self._connection() as connection:
            connection.execute("BEGIN")
            stats = dict(connection.execute(
                """
                SELECT COUNT(*) AS total,
                    COUNT(CASE WHEN effective_action = 'spam' THEN 1 END) AS spam,
                    COUNT(CASE WHEN effective_action = 'a_verifier' THEN 1 END) AS review,
                    COUNT(CASE WHEN effective_action = 'boite_reception' THEN 1 END) AS inbox,
                    (SELECT COUNT(*) FROM corrections) AS corrections,
                    (SELECT COUNT(DISTINCT analysis_id) FROM corrections) AS corrected_analyses
                FROM analyses
                """
            ).fetchone())
            stats["by_day"] = [dict(row) for row in connection.execute(
                """
                SELECT substr(created_at, 1, 10) AS day,
                    COUNT(*) AS total,
                    COUNT(CASE WHEN effective_action = 'spam' THEN 1 END) AS spam,
                    COUNT(CASE WHEN effective_action = 'a_verifier' THEN 1 END) AS review,
                    COUNT(CASE WHEN effective_action = 'boite_reception' THEN 1 END) AS inbox
                FROM analyses
                GROUP BY day
                ORDER BY day
                """
            )]
            stats["spam_rate"] = stats["spam"] / stats["total"] if stats["total"] else 0.0
            return stats

    def get_analysis(self, analysis_id: int) -> dict | None:
        """Retourner l’analyse et sa décision effective actuelle."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, agent_action, effective_action, created_at, mode, duration_ms
                FROM analyses
                WHERE id = ?
                """,
                (analysis_id,),
            ).fetchone()
            return None if row is None else dict(row)

    def recent_analyses(self, limit: int = 25) -> list[dict]:
        """Retourner les dernières analyses, des plus récentes aux plus anciennes."""
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(
                """
                SELECT id, agent_action, effective_action, created_at, mode, duration_ms
                FROM analyses
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            )]

    def recent_corrections(self, limit: int = 25) -> list[dict]:
        """Retourner les dernières corrections, avec les décisions avant et après."""
        with self._connection() as connection:
            return [dict(row) for row in connection.execute(
                """
                SELECT c.id, c.analysis_id, a.agent_action, c.from_action, c.to_action, c.created_at
                FROM corrections AS c
                JOIN analyses AS a ON a.id = c.analysis_id
                ORDER BY c.id DESC
                LIMIT ?
                """,
                (limit,),
            )]
