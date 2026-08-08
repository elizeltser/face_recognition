"""Incremental greedy face clustering by cosine similarity to representative embeddings."""

import numpy as np


class ClusterStore:
    def __init__(self, reps: dict[int, list[np.ndarray]], next_person_id: int,
                 threshold: float, rep_max: int):
        self.reps = reps
        self.next_person_id = next_person_id
        self.threshold = threshold
        self.rep_max = rep_max

    def match_or_create(self, embedding: np.ndarray) -> tuple[int, float | None]:
        """Match embedding against existing clusters; create a new one if no
        cluster clears the similarity threshold. Returns (person_id, best_sim),
        where best_sim is None when a brand-new cluster was created."""
        best_pid = None
        best_sim = -1.0
        for pid, vecs in self.reps.items():
            sim = max(float(np.dot(embedding, v)) for v in vecs)
            if sim > best_sim:
                best_sim = sim
                best_pid = pid

        if best_pid is not None and best_sim >= self.threshold:
            self._maybe_add_rep(best_pid, embedding)
            return best_pid, best_sim

        pid = self.next_person_id
        self.next_person_id += 1
        self.reps[pid] = [embedding]
        return pid, None

    def _maybe_add_rep(self, pid: int, embedding: np.ndarray):
        vecs = self.reps[pid]
        if len(vecs) < self.rep_max:
            vecs.append(embedding)
