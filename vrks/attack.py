"""The attacker: segment keystrokes from head pose, then classify which key was pressed.

Threat model: a malicious app or web page reads head pose (no special permission needed)
while the victim types in another app. The attacker trains on **other people's** sessions,
never on the victim's.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from .sim import KEY_INDEX, KEYS, Session


def segment(session: Session, smooth_s: float = 0.1, min_len: int = 4) -> list[tuple[int, int]]:
    """Find dwell periods: runs where the low-pass-filtered angular speed is locally low.

    Smoothing (~100 ms) removes sensor noise and tremor. The threshold adapts to each
    session's own speed distribution, so the attacker copes with noisy or quantized streams.
    """
    hz = 1.0 / (session.t[1] - session.t[0])
    w = max(int(smooth_s * hz) | 1, 3)
    kernel = np.hanning(w + 2)[1:-1]
    kernel /= kernel.sum()
    smooth = np.apply_along_axis(lambda v: np.convolve(v, kernel, mode="same"), 0, session.pose)
    speed = np.linalg.norm(np.gradient(smooth, axis=0), axis=1) * hz
    thresh = np.percentile(speed, 40)
    still = speed < thresh
    runs, start = [], None
    for i, st in enumerate(np.append(still, False)):
        if st and start is None:
            start = i
        elif not st and start is not None:
            if i - start >= min_len:
                runs.append((start, i))
            start = None
    return runs


def features(session: Session, runs: list[tuple[int, int]]) -> np.ndarray:
    """Per-keystroke features, normalised per session so a user's personal bias cancels out."""
    centers = np.array([session.pose[a:b].mean(axis=0) for a, b in runs])
    if len(centers) == 0:
        return np.empty((0, 8))
    mu, sd = centers.mean(axis=0), centers.std(axis=0) + 1e-6
    z = (centers - mu) / sd
    prev = np.vstack([z[:1], z[:-1]])
    nxt = np.vstack([z[1:], z[-1:]])
    rank = np.argsort(np.argsort(centers, axis=0), axis=0) / max(len(centers) - 1, 1)
    return np.hstack([z, z - prev, nxt - z, rank])


def label_runs(session: Session, runs: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Ground truth: match each detected dwell to the key press whose time falls inside it."""
    labels, keep = [], []
    for j, (a, b) in enumerate(runs):
        t0, t1 = session.t[a], session.t[b - 1]
        hit = np.where((session.press_times >= t0) & (session.press_times <= t1))[0]
        if len(hit) == 1:
            labels.append(KEY_INDEX[session.text[hit[0]]])
            keep.append(j)
    return np.asarray(labels), np.asarray(keep, dtype=int)


def dataset(sessions: list[Session]) -> tuple[np.ndarray, np.ndarray, float]:
    X, y, found, total = [], [], 0, 0
    for s in sessions:
        runs = segment(s)
        f = features(s, runs)
        lab, keep = label_runs(s, runs)
        if len(keep):
            X.append(f[keep]); y.append(lab)
        found += len(keep); total += len(s.text)
    if not X:
        return np.empty((0, 8)), np.empty(0, dtype=int), 0.0
    return np.vstack(X), np.concatenate(y), found / total


class KeystrokeInference:
    def __init__(self, seed: int = 0):
        self.clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)

    def fit(self, sessions: list[Session]) -> "KeystrokeInference":
        X, y, self.train_segmentation_recall = dataset(sessions)
        if len(y) == 0:
            raise ValueError("no keystrokes could be segmented from the training sessions")
        self.clf.fit(X, y)
        return self

    def evaluate(self, sessions: list[Session]) -> dict:
        X, y, seg = dataset(sessions)
        if len(y) == 0:
            return {"segmentation_recall": 0.0, "top1": 0.0, "top3": 0.0, "chance": 1 / len(KEYS)}
        proba = self.clf.predict_proba(X)
        classes = self.clf.classes_
        top = classes[np.argsort(-proba, axis=1)]
        return {
            "segmentation_recall": seg,
            "top1": float(np.mean(top[:, 0] == y)),
            "top3": float(np.mean([yy in t[:3] for yy, t in zip(y, top)])),
            "chance": 1 / len(KEYS),
        }

    def key_proba(self, session: Session) -> tuple[np.ndarray, list[tuple[int, int]]]:
        runs = segment(session)
        p = np.zeros((len(runs), len(KEYS)))
        if runs:
            p[:, self.clf.classes_] = self.clf.predict_proba(features(session, runs))
        return p, runs

    def recover_words(self, session: Session, dictionary: list[str]) -> list[str]:
        """Split predicted keystrokes on likely spaces and match each chunk to the most probable word."""
        p, _ = self.key_proba(session)
        space = KEY_INDEX[" "]
        chunks, cur = [], []
        for row in p:
            if row.argmax() == space:
                if cur:
                    chunks.append(np.array(cur)); cur = []
            else:
                cur.append(row)
        if cur:
            chunks.append(np.array(cur))
        out = []
        for ch in chunks:
            lp = np.log(ch.clip(1e-4))
            cands = [w for w in dictionary if len(w) == len(ch)]
            if not cands:
                out.append("?" * len(ch)); continue
            scores = [sum(lp[i, KEY_INDEX[c]] for i, c in enumerate(w)) for w in cands]
            out.append(cands[int(np.argmax(scores))])
        return out
