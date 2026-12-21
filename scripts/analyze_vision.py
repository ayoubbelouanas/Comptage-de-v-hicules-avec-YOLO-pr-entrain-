"""Rejouer les traces du benchmark pour étudier les buffers et les votes sans YOLO."""

import argparse
import json
import os
import sys
from collections import Counter, deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

from monprojet.config import VEHICLE_CLASSES, TrackerConfig, validate_integer
from monprojet.contracts import Detection, FrameResult
from monprojet.tracker import VehicleTracker
from scripts.benchmark_vision import buffer_frames, track_metrics
from scripts.demo_tracking import TrackingStats


@dataclass(frozen=True, slots=True)
class Vote:
    class_id: int
    support: float

    @property
    def class_name(self) -> str:
        return VEHICLE_CLASSES[self.class_id]


class ClassVote:
    """Estimation séparée de la classe brute et de sa confiance."""

    def __init__(self, window: int, weighted: bool) -> None:
        validate_integer("window", window)
        self.window = window
        self.weighted = weighted
        self.history: dict[int, deque] = {}

    def retain(self, live: set[int]) -> None:
        for key in self.history.keys() - live:
            del self.history[key]

    def update(self, identity: int, label: int, confidence: float) -> Vote:
        if identity not in self.history:
            self.history[identity] = deque(maxlen=self.window)
        history = self.history[identity]
        history.append((label, confidence if self.weighted else 1.0))
        # En cas d'égalité, max conserve le premier maximum (classe la plus récente).
        scores = Counter()
        for category, weight in reversed(history):
            scores[category] += weight
        winner = max(scores, key=scores.get)
        total = scores.total()
        return Vote(winner, scores[winner] / total if total else 0.0)

    def bytes_estimate(self) -> int:
        """Taille logique des conteneurs et valeurs, références partagées comptées à chaque usage."""
        size = sys.getsizeof(self.history)
        for key, queue in self.history.items():
            size += sys.getsizeof(key) + sys.getsizeof(queue)
            size += sum(sys.getsizeof(pair) + sum(map(sys.getsizeof, pair)) for pair in queue)
        return size


def rows(path: Path) -> Iterator[dict]:
    """Lire la trace JSONL associée au bilan sans charger la vidéo."""
    with path.with_suffix(".jsonl").open(encoding="utf8") as source:
        for line in source:
            yield json.loads(line)


def votes(path: Path, window: int, weighted: bool) -> dict:
    """Mesurer le vote sur les observations publiées, sans modifier les pistes."""
    policy = ClassVote(window, weighted)
    changes = peak = observations = 0
    elapsed = 0.0
    previous = {}
    delays = Counter()
    for row in rows(path):
        live = set(row["live"])
        t = perf_counter()
        policy.retain(live)
        decisions = [policy.update(key, label, score) for key, label, score, *_ in row["tracks"]]
        elapsed += perf_counter() - t
        peak = max(peak, policy.bytes_estimate())
        for key in previous.keys() - live:
            del previous[key]
        for (key, raw, *_), vote in zip(row["tracks"], decisions, strict=True):
            observations += 1
            old, last, run, lag = previous.get(key, (raw, vote.class_id, 0, None))
            changes += last != vote.class_id
            # Chaque nouvelle série brute après un changement, observée au moins 10 fois.
            if old != raw:
                run, lag = 0, -1
            if lag == -1 and vote.class_id == raw:
                lag = run
            run += 1
            if run == 10 and lag is not None:
                delays[lag] += 1
            previous[key] = (raw, vote.class_id, run, lag)
    return dict(window=window, weighted=weighted, changes=changes, delays=dict(delays),
                peak_bytes=peak, us_per_obs=elapsed * 1e6 / observations if observations else None)


def replay(path: Path, meta: dict, buffer: int) -> dict:
    """Rejouer les détections avec un buffer en images et une session neuve."""
    config = TrackerConfig(**{name: meta[name] for name in (
        "track_high_thresh", "track_low_thresh", "new_track_thresh", "match_thresh", "fuse_score"
    )}, track_buffer=buffer)
    session = VehicleTracker(config, meta["fps"], width=meta["width"], height=meta["height"])
    stats = TrackingStats()
    lost = []
    gaps = Counter()
    differences = 0
    for index, row in enumerate(rows(path)):
        if index != row["index"]:
            raise ValueError("Trace non séquentielle.")
        detections = tuple(Detection(k, VEHICLE_CLASSES[k], score, tuple(box))
                           for k, score, *box in row["detections"])
        timestamp = index / meta["fps"]
        tracks = session.update(detections, index, timestamp)
        differences += row["tracks"] != [[t.track_id, t.class_id, t.confidence, *t.bbox] for t in tracks]
        for vehicle in tracks:
            if vehicle.track_id in stats.last_seen:
                gap = index - stats.last_seen[vehicle.track_id][0] - 1
                if gap > 0:
                    gaps[gap] += 1
        stats.observe(FrameResult(index, timestamp, detections, tracks))
        lost.append(len(session._backend.lost_stracks))
    if len(lost) != meta["frames"] or (buffer == meta["track_buffer"] and differences):
        raise ValueError("Relecture incomplète ou incompatible avec la référence.")
    return dict(buffer=buffer, different_frames=differences, lost_mean=mean(lost),
                lost_peak=max(lost), gap_histogram=dict(gaps), **track_metrics(stats))


def analyze(path: Path) -> dict:
    meta = json.loads(path.read_text(encoding="utf8"))
    buffers = [meta["track_buffer"], *(buffer_frames(meta["fps"], s) for s in (0.5, 1, 1.5))]
    return dict(trial=path.stem, video=meta["video"],
                buffers=[replay(path, meta, b) for b in dict.fromkeys(buffers)],
                votes=[votes(path, n, weighted) for n in (1, 5, 10)
                       for weighted in ((False, True) if n > 1 else (False,))])


def compare(a: Path, b: Path) -> dict:
    """Comparer les listes ordonnées de deux passages sur le même extrait."""
    left, right = (json.loads(p.read_text(encoding="utf8")) for p in (a, b))
    if any(left[k] != right[k] for k in ("path", "start", "frames", "fps")):
        raise ValueError("Extraits différents.")
    differences = detections = counts = seen = 0
    first = None
    for x, y in zip(rows(a), rows(b), strict=True):
        if x["index"] != seen or y["index"] != seen:
            raise ValueError("Index incompatibles.")
        seen += 1
        detections += x["detections"] != y["detections"]
        counts += len(x["tracks"]) != len(y["tracks"])
        if x["tracks"] != y["tracks"]:
            differences += 1
            if first is None:
                first = x["index"]
    if seen != left["frames"]:
        raise ValueError("Traces incomplètes.")
    return dict(left=a.stem, right=b.stem, detections=detections, tracks=differences,
                counts=counts, first=first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+", help="Fichiers trial-*.json avec traces JSONL.")
    parser.add_argument("--compare", action="store_true", help="Comparer deux passages image par image.")
    args = parser.parse_args()
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    if args.compare and len(args.trials) != 2:
        parser.error("Indiquer exactement deux essais.")
    results = compare(*args.trials) if args.compare else [analyze(p) for p in args.trials]
    print(json.dumps(results, indent=2))
