"""Read-only search projection for independent member intents and shared questions."""

from __future__ import annotations

import math
import sqlite3
from array import array
from collections.abc import Sequence

import numpy as np

from agentexp.text import content_words, situation_terms


def _best(values: np.ndarray, limit: int) -> np.ndarray:
    """Deterministic top k, breaking ties by the order of the sorted IDs."""
    if len(values) <= limit:
        return np.argsort(-values, kind="stable")
    cut = np.partition(values, -limit)[-limit]
    ahead = np.flatnonzero(values > cut)
    ties = np.flatnonzero(values == cut)[: limit - len(ahead)]
    ids = np.concatenate([ahead, ties])
    return ids[np.argsort(-values[ids], kind="stable")]


class MemberIndex:
    """The member score matrix never includes the parent question."""

    def __init__(
        self, conn: sqlite3.Connection, dimension: int, version: int, *, pending: bool = False
    ):
        self.key = (dimension, version, pending)
        # A partially upgraded library can still serve guidance and positive conditions.
        # Do not expand unindexed records through a parent label alone.
        sources = "SELECT unit_id FROM experience_intents WHERE length(vector)=?"
        args = [dimension * 4]
        if pending:
            sources += (
                " UNION SELECT unit_id FROM keys WHERE kind IN ('guidance','condition') "
                "AND length(vector)=?"
            )
            args.append(dimension * 4)
        self.ids = [
            uid
            for (uid,) in conn.execute(
                f"SELECT id FROM units WHERE status='admitted' AND id IN ({sources}) ORDER BY id",
                args,
            )
        ]
        self.codes = {uid: i for i, uid in enumerate(self.ids)}
        self.matrix = np.zeros((len(self.ids), dimension), dtype=np.float32)
        self._guidance: np.ndarray | None = None
        self._situations: dict[str, array] | None = None
        totals = np.zeros(len(self.ids), dtype=np.float32)
        weights = {"intent": 0.45, "guidance": 0.30, "condition": 0.25}
        for uid, kind, blob in conn.execute(
            "SELECT unit_id,'intent',vector FROM experience_intents UNION ALL "
            "SELECT unit_id,kind,vector FROM keys WHERE kind IN ('guidance','condition')"
        ):
            if uid not in self.codes or not blob or len(blob) != dimension * 4:
                continue
            v = np.frombuffer(blob, dtype=np.float32)
            norm = np.linalg.norm(v)
            if norm and np.isfinite(norm):
                i = self.codes[uid]
                self.matrix[i] += weights[kind] * (v / norm)
                totals[i] += weights[kind]
        self.matrix /= np.where(totals > 0, totals, 1.0)[:, None]
        self._member_norms = np.linalg.norm(self.matrix, axis=1)
        self.refresh_nodes(conn)

    def _guide_scores(self, conn: sqlite3.Connection, query: np.ndarray) -> np.ndarray:
        """Load separately only when the supplementary guidance channel is used."""
        if self._guidance is None:
            matrix = np.zeros_like(self.matrix)
            for uid, blob in conn.execute(
                "SELECT unit_id,vector FROM keys WHERE kind='guidance' AND length(vector)=?",
                (query.nbytes,),
            ):
                if uid not in self.codes:
                    continue
                v = np.frombuffer(blob, dtype=np.float32)
                norm = np.linalg.norm(v)
                if norm and np.isfinite(norm):
                    matrix[self.codes[uid]] = v / norm
            self._guidance = matrix
        return self._guidance @ query

    def refresh_nodes(self, conn: sqlite3.Connection) -> None:
        dim = self.matrix.shape[1]
        self.pids = [pid for (pid,) in conn.execute("SELECT id FROM decision_points ORDER BY id")]
        positions = {pid: j for j, pid in enumerate(self.pids)}
        # Sentinel for members without a node. A missing node provides no bonus.
        self.parent = np.full(len(self.ids), len(self.pids), dtype=np.int32)
        self.goals = np.zeros((len(self.pids) + 1, dim), dtype=np.float32)
        for uid, pid in conn.execute("SELECT unit_id,point_id FROM decision_members"):
            if uid in self.codes:
                self.parent[self.codes[uid]] = positions[pid]
        for pid, blob in conn.execute(
            "SELECT unit_id,vector FROM keys JOIN decision_points ON unit_id=id "
            "WHERE kind='goal' AND length(vector)=?",
            (dim * 4,),
        ):
            v = np.frombuffer(blob, dtype=np.float32)
            norm = np.linalg.norm(v)
            if norm and np.isfinite(norm):
                self.goals[positions[pid]] = v / norm

    def _situation_scores(self, conn: sqlite3.Connection, text: str) -> np.ndarray:
        """Accumulate IDF once per shared term, only for prepared, admitted members."""
        values = np.zeros(len(self.ids), dtype=np.float32)
        terms = situation_terms(text)
        if not terms:
            return values
        if self._situations is None:
            postings: dict[str, array] = {}
            for uid, when in conn.execute(
                "SELECT id, json_extract(data, '$.conditions.when') FROM units "
                "WHERE status='admitted'"
            ):
                if uid not in self.codes or not when:
                    continue
                for term in situation_terms(when):
                    if term not in postings:
                        postings[term] = array("I")
                    postings[term].append(self.codes[uid])
            self._situations = postings
        for term in sorted(terms):
            if ids := self._situations.get(term):
                values[np.asarray(ids)] += math.log((len(values) + 1) / (len(ids) + 1))
        return values

    def _cross_candidates(
        self, conn: sqlite3.Connection, head: np.ndarray, direct: np.ndarray,
        scores: np.ndarray, n: int, text: str,
    ) -> np.ndarray:
        """Keep the guided prefix and select one member per unseen decision point."""
        missing = len(self.pids)
        seen = set(self.parent[head].tolist())
        seen.add(missing)
        available = np.flatnonzero(~np.isin(self.parent, list(seen)))
        if not len(available):
            return head
        extra: list[int] = []

        def take(values: np.ndarray, until: int, *, order: np.ndarray | None = None) -> None:
            if order is None:
                order = np.argsort(-values[available], kind="stable")
            for i in available[order]:
                if len(extra) >= until:
                    break
                pid = int(self.parent[i])
                if pid not in seen and values[i] > 0:
                    extra.append(int(i))
                    seen.add(pid)
                    scores[i] = max(scores[i], values[i])

        if text:
            # Bound long queries. Lexical evidence changes selection, never the
            # semantic admission threshold or the direct relevance measurement.
            evidence = self._situation_scores(conn, text)
            if evidence[available].any():
                # The average of intent, guidance and condition vectors is
                # shorter when those fields express the task differently.
                # Let cosine recover that signal without stacking bonuses.
                cosine = np.divide(
                    direct, self._member_norms, out=np.zeros_like(direct),
                    where=self._member_norms > 1e-6,
                )
                bonus = np.maximum(0.004 * evidence, 0.5 * (cosine - direct))
                priority = direct + np.minimum(bonus, 0.16)
                # Keep lexical evidence as the tie-break for identical vectors.
                order = np.lexsort((-evidence[available], -priority[available]))
                take(direct, n, order=order)
                return np.concatenate([head, np.asarray(extra, dtype=np.intp)])
        # Use one vote per seed question, even when many answers share a label.
        seeds = list(dict.fromkeys(int(i) for i in self.parent[head] if i != missing))[:6]
        if not seeds or self._guidance is None:
            return head
        center = self.goals[seeds].mean(axis=0)
        norm = np.linalg.norm(center)
        if norm:
            # Freeze the second route before adding any direct-score boosts.
            related = 0.55 * scores + 0.45 * (self._guidance @ (center / norm))
            take(direct, (n + 1) // 2)
            take(related, n)
        if len(extra) < n:
            take(direct, n)
        return np.concatenate([head, np.asarray(extra, dtype=np.intp)])

    @staticmethod
    def lexical(conn: sqlite3.Connection, text: str, limit: int) -> list[str]:
        terms = list(dict.fromkeys(content_words(text)))
        if not terms:
            return []
        query = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
        return [
            uid
            for (uid,) in conn.execute(
                "SELECT unit_id FROM intent_fts WHERE intent_fts MATCH ? "
                "ORDER BY bm25(intent_fts),rowid LIMIT ?",
                (query, limit),
            )
        ]

    def search(
        self,
        conn: sqlite3.Connection,
        text: str,
        vector: Sequence[float],
        *,
        limit: int,
        node_weight: float,
        expand_nodes: bool,
        lexical: bool,
        guided_recall: bool = False,
        cross_recall: bool = False,
    ) -> list[tuple[str, float, float]]:
        query = np.asarray(vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if not norm or not np.isfinite(norm) or not self.ids or limit < 1:
            return []
        query = query / norm
        direct = self.matrix @ query
        candidates = _best(direct, max(60, limit))
        selected = np.zeros(len(self.ids), dtype=bool)
        selected[candidates] = True
        scores = direct.copy()
        if expand_nodes or node_weight:
            node_scores = self.goals @ query
            if expand_nodes:
                top = _best(node_scores[:-1], 20)
                selected |= np.isin(self.parent, top[node_scores[top] > 0])
            if node_weight:
                # Preserve the direct score on libraries only partially organized.
                node_scores[-1] = 0
                bound = self.parent != len(self.pids)
                scores[bound] = (1 - node_weight) * direct[bound] + (
                    node_weight * node_scores[self.parent[bound]]
                )
        if lexical:
            for rank, uid in enumerate(self.lexical(conn, text, 30)):
                if uid in self.codes:
                    i = self.codes[uid]
                    selected[i] = True
                    # Bounded exact-term evidence, independent of shared goal text.
                    scores[i] += 0.015 / (1 + rank / 10)
        pool = np.flatnonzero(selected)
        size = min(limit, 120)
        if cross_recall:
            guided_recall = True
            size = min(size, 48)
        if guided_recall and size > 30 and len(self.ids) > 30:
            # Keep the first pass intact. The remaining slots compete across all
            # members, including advice missed by the first vector/FTS cut.
            head = pool[_best(scores[pool], 30)]
            extra = 0.40 * scores + 0.60 * self._guide_scores(conn, query)
            extra[head] = -np.inf
            tail = _best(extra, min(size - len(head), len(self.ids) - len(head)))
            # The tail order comes from the guidance channel. A weak guidance
            # match must not make a valid first-pass hit fail min_similarity.
            scores[tail] = np.maximum(scores[tail], extra[tail])
            best = np.concatenate([head, tail])
        else:
            best = pool[_best(scores[pool], size)]
        if cross_recall and limit > 48 and len(best) == 48:
            best = self._cross_candidates(
                conn, best, direct, scores, min(limit - 48, 12), text if lexical else ""
            )
        return [(self.ids[i], float(scores[i]), float(direct[i])) for i in best]
