"""Évaluation du comptage par rapport à une vérité terrain annotée manuellement.

Responsable : personne 2 (comptage et évaluation).

Contenu :

* :class:`VideoAnnotation` — vérité terrain d'une vidéo (``data/annotations/*.json``) ;
* :func:`match_events` — appariement un-à-un des passages prédits et réels ;
* :func:`evaluate_video` — erreurs de comptage, précision, rappel, doublons, manqués ;
* :func:`summarize` — agrégation sur un jeu de vidéos et critères d'acceptation ;
* :func:`compare_systems` et :func:`format_markdown_report` — comparaison YOLO / baseline.

Définitions (étude de conception, section 5) :

* erreur absolue = ``|compté - réel|`` ;
* erreur relative (%) = ``100 × |compté - réel| / réel``, seulement si ``réel > 0`` ;
* critère 1 : moyenne des erreurs relatives par vidéo ≤ 10 % (vidéos avec au moins un passage) ;
* critère 2 : erreur relative de chaque vidéo ≤ 20 % ;
* critère 6 : erreur moyenne inférieure à celle de la baseline OpenCV.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .counter import CATEGORY_NAMES, UNKNOWN_CLASS, CountingLine, CrossingEvent

type Record = dict[str, object]
Split = Literal["dev", "test"]
AnnotationStatus = Literal["draft", "validated"]


# --------------------------------------------------------------------------- #
# Vérité terrain
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class GroundTruthEvent:
    """Passage réel noté par un annotateur humain."""

    frame_index: int
    class_name: str
    direction: str
    note: str = ""

    def __post_init__(self) -> None:
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ValueError("frame_index doit être un entier positif ou nul.")
        if self.class_name not in CATEGORY_NAMES:
            raise ValueError(f"Catégorie inconnue dans la vérité terrain : {self.class_name!r}")

    def to_dict(self) -> Record:
        data: Record = {"frame_index": self.frame_index, "class_name": self.class_name, "direction": self.direction}
        if self.note:
            data["note"] = self.note
        return data


@dataclass(frozen=True, slots=True)
class VideoAnnotation:
    """Vérité terrain et métadonnées de traçabilité d'une vidéo."""

    video: str
    split: Split
    fps: float
    line: CountingLine
    events: tuple[GroundTruthEvent, ...] = ()
    status: AnnotationStatus = "draft"
    frame_count: int | None = None
    annotated_frames: int | None = None
    source: str = ""
    license: str = ""
    annotator: str = ""
    annotated_on: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.video, str) or not self.video.lower().endswith(".mp4"):
            raise ValueError("video doit être un nom de fichier MP4.")
        if self.split not in ("dev", "test"):
            raise ValueError("split doit valoir 'dev' ou 'test'.")
        if self.status not in ("draft", "validated"):
            raise ValueError("status doit valoir 'draft' ou 'validated'.")
        if type(self.fps) not in (int, float) or not self.fps > 0:
            raise ValueError("fps doit être strictement positif.")
        for event in self.events:
            if event.direction not in self.line.directions:
                raise ValueError(f"Sens inconnu {event.direction!r} pour la ligne {self.line.name!r}.")
            if self.annotated_frames is not None and event.frame_index >= self.annotated_frames:
                raise ValueError("Un passage annoté dépasse la plage annotated_frames.")

    @property
    def total(self) -> int:
        return len(self.events)

    def to_dict(self) -> Record:
        return {
            "video": self.video,
            "split": self.split,
            "status": self.status,
            "fps": self.fps,
            "frame_count": self.frame_count,
            "annotated_frames": self.annotated_frames,
            "line": self.line.to_dict(),
            "source": self.source,
            "license": self.license,
            "annotator": self.annotator,
            "annotated_on": self.annotated_on,
            "notes": self.notes,
            "events": [e.to_dict() for e in self.events],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> VideoAnnotation:
        line_data = data.get("line")
        if not isinstance(line_data, Mapping):
            raise ValueError("L'annotation doit contenir une ligne.")
        raw_events = data.get("events", [])
        if not isinstance(raw_events, list):
            raise ValueError("events doit être une liste.")
        events = tuple(
            GroundTruthEvent(
                frame_index=item["frame_index"],
                class_name=item["class_name"],
                direction=item["direction"],
                note=item.get("note", ""),
            )
            for item in raw_events
        )
        optional_int = lambda key: None if data.get(key) is None else int(data[key])  # noqa: E731
        return cls(
            video=str(data["video"]),
            split=data.get("split", "dev"),  # type: ignore[arg-type]
            fps=float(data["fps"]),  # type: ignore[arg-type]
            line=CountingLine.from_dict(line_data),
            events=tuple(sorted(events, key=lambda e: e.frame_index)),
            status=data.get("status", "draft"),  # type: ignore[arg-type]
            frame_count=optional_int("frame_count"),
            annotated_frames=optional_int("annotated_frames"),
            source=str(data.get("source", "")),
            license=str(data.get("license", "")),
            annotator=str(data.get("annotator", "")),
            annotated_on=str(data.get("annotated_on", "")),
            notes=str(data.get("notes", "")),
        )

    @classmethod
    def load(cls, path: Path) -> VideoAnnotation:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_annotations(
    directory: Path,
    *,
    split: Split | None = None,
    validated_only: bool = False,
) -> tuple[VideoAnnotation, ...]:
    """Charge les annotations ``*.json`` d'un dossier (les fichiers ``_*.json`` sont ignorés)."""
    annotations = []
    for path in sorted(Path(directory).glob("*.json")):
        if path.name.startswith("_"):
            continue
        annotation = VideoAnnotation.load(path)
        if split is not None and annotation.split != split:
            continue
        if validated_only and annotation.status != "validated":
            continue
        annotations.append(annotation)
    return tuple(annotations)


# --------------------------------------------------------------------------- #
# Appariement des événements
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class MatchResult:
    matches: tuple[tuple[CrossingEvent, GroundTruthEvent], ...]
    duplicates: tuple[CrossingEvent, ...]
    spurious: tuple[CrossingEvent, ...]
    missed: tuple[GroundTruthEvent, ...]

    @property
    def false_positives(self) -> tuple[CrossingEvent, ...]:
        return self.duplicates + self.spurious


def match_events(
    predicted: Sequence[CrossingEvent],
    truth: Sequence[GroundTruthEvent],
    *,
    tolerance_frames: int = 15,
) -> MatchResult:
    """Apparie un-à-un prédictions et vérité terrain, même sens et écart ≤ tolérance.

    L'appariement glouton traite les paires par écart temporel croissant (puis par
    ordre d'apparition). Il n'est pas garanti optimal lorsque plusieurs passages
    d'un même sens se suivent à moins d'une tolérance d'intervalle ; ce cas est
    rare avec une tolérance courte et reste signalé comme limite dans le rapport.

    Un faux positif est classé ``duplicate`` s'il provient d'une piste déjà
    appariée ou s'il tombe dans la tolérance d'un passage réel déjà pris
    (double comptage) ; sinon il est ``spurious`` (fausse détection).
    """
    if type(tolerance_frames) is not int or tolerance_frames < 0:
        raise ValueError("tolerance_frames doit être un entier positif ou nul.")
    candidates = sorted(
        (abs(p.frame_index - t.frame_index), i, j)
        for i, p in enumerate(predicted)
        for j, t in enumerate(truth)
        if p.direction == t.direction and abs(p.frame_index - t.frame_index) <= tolerance_frames
    )
    used_p: set[int] = set()
    used_t: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for _, i, j in candidates:
        if i in used_p or j in used_t:
            continue
        used_p.add(i)
        used_t.add(j)
        pairs.append((i, j))
    pairs.sort()
    matched_tracks = {predicted[i].track_id for i, _ in pairs}
    duplicates, spurious = [], []
    for i, p in enumerate(predicted):
        if i in used_p:
            continue
        near_taken = any(
            j in used_t and t.direction == p.direction and abs(t.frame_index - p.frame_index) <= tolerance_frames
            for j, t in enumerate(truth)
        )
        (duplicates if p.track_id in matched_tracks or near_taken else spurious).append(p)
    return MatchResult(
        matches=tuple((predicted[i], truth[j]) for i, j in pairs),
        duplicates=tuple(duplicates),
        spurious=tuple(spurious),
        missed=tuple(t for j, t in enumerate(truth) if j not in used_t),
    )


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class CountError:
    predicted: int
    actual: int

    @property
    def signed_error(self) -> int:
        """Positif = surcomptage, négatif = sous-comptage."""
        return self.predicted - self.actual

    @property
    def absolute_error(self) -> int:
        return abs(self.signed_error)

    @property
    def relative_error(self) -> float | None:
        """Erreur relative en %, ``None`` si aucun passage réel."""
        return None if self.actual == 0 else 100.0 * self.absolute_error / self.actual

    def to_dict(self) -> Record:
        return {
            "predicted": self.predicted,
            "actual": self.actual,
            "signed_error": self.signed_error,
            "absolute_error": self.absolute_error,
            "relative_error_pct": _round(self.relative_error),
        }


def _ratio(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else numerator / denominator


def _round(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(value, digits)


def _f1(precision: float | None, recall: float | None) -> float | None:
    if precision is None or recall is None or precision + recall == 0:
        return None if precision is None or recall is None else 0.0
    return 2 * precision * recall / (precision + recall)


@dataclass(frozen=True, slots=True)
class VideoEvaluation:
    """Résultat d'un système (``yolo`` ou ``baseline``) sur une vidéo."""

    video: str
    system: str
    total: CountError
    by_direction: dict[str, CountError]
    by_class: dict[str, CountError]
    true_positives: int
    duplicates: int
    spurious: int
    missed: int
    class_correct: int
    tolerance_frames: int
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def false_positives(self) -> int:
        return self.duplicates + self.spurious

    @property
    def precision(self) -> float | None:
        return _ratio(self.true_positives, self.true_positives + self.false_positives)

    @property
    def recall(self) -> float | None:
        return _ratio(self.true_positives, self.true_positives + self.missed)

    @property
    def f1(self) -> float | None:
        return _f1(self.precision, self.recall)

    @property
    def class_accuracy(self) -> float | None:
        """Part des passages appariés dont la catégorie est correcte."""
        return _ratio(self.class_correct, self.true_positives)

    def to_dict(self) -> Record:
        return {
            "video": self.video,
            "system": self.system,
            "tolerance_frames": self.tolerance_frames,
            "total": self.total.to_dict(),
            "by_direction": {k: v.to_dict() for k, v in self.by_direction.items()},
            "by_class": {k: v.to_dict() for k, v in self.by_class.items()},
            "events": {
                "true_positives": self.true_positives,
                "false_positives": self.false_positives,
                "duplicates": self.duplicates,
                "spurious": self.spurious,
                "missed": self.missed,
                "precision": _round(self.precision, 4),
                "recall": _round(self.recall, 4),
                "f1": _round(self.f1, 4),
                "class_accuracy": _round(self.class_accuracy, 4),
            },
            **({"extra": self.extra} if self.extra else {}),
        }


def evaluate_video(
    annotation: VideoAnnotation,
    predicted: Iterable[CrossingEvent],
    *,
    system: str = "yolo",
    tolerance_frames: int = 15,
    extra: Mapping[str, object] | None = None,
) -> VideoEvaluation:
    """Compare les événements d'un système à la vérité terrain d'une vidéo.

    Les prédictions situées au-delà de ``annotation.annotated_frames`` sont ignorées,
    pour ne pas pénaliser un système sur une plage non annotée.
    """
    events = sorted(predicted, key=lambda e: (e.frame_index, e.track_id))
    if annotation.annotated_frames is not None:
        events = [e for e in events if e.frame_index < annotation.annotated_frames]
    match = match_events(events, annotation.events, tolerance_frames=tolerance_frames)

    directions = annotation.line.directions
    pred_dir = Counter(e.direction for e in events)
    true_dir = Counter(e.direction for e in annotation.events)
    pred_cls = Counter(e.class_name for e in events)
    true_cls = Counter(e.class_name for e in annotation.events)
    classes = [*CATEGORY_NAMES] + ([UNKNOWN_CLASS] if pred_cls.get(UNKNOWN_CLASS) else [])

    return VideoEvaluation(
        video=annotation.video,
        system=system,
        total=CountError(len(events), annotation.total),
        by_direction={d: CountError(pred_dir.get(d, 0), true_dir.get(d, 0)) for d in directions},
        by_class={c: CountError(pred_cls.get(c, 0), true_cls.get(c, 0)) for c in classes},
        true_positives=len(match.matches),
        duplicates=len(match.duplicates),
        spurious=len(match.spurious),
        missed=len(match.missed),
        class_correct=sum(p.class_name == t.class_name for p, t in match.matches),
        tolerance_frames=tolerance_frames,
        extra=dict(extra or {}),
    )


# --------------------------------------------------------------------------- #
# Agrégation et critères d'acceptation
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class AcceptanceCriteria:
    max_mean_relative_error: float = 10.0
    max_video_relative_error: float = 20.0

    def to_dict(self) -> Record:
        return {
            "max_mean_relative_error_pct": self.max_mean_relative_error,
            "max_video_relative_error_pct": self.max_video_relative_error,
        }


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    system: str
    videos: tuple[VideoEvaluation, ...]
    criteria: AcceptanceCriteria = AcceptanceCriteria()

    @property
    def scored_videos(self) -> tuple[VideoEvaluation, ...]:
        """Vidéos contenant au moins un passage réel (seules à entrer dans la moyenne relative)."""
        return tuple(v for v in self.videos if v.total.actual > 0)

    @property
    def mean_relative_error(self) -> float | None:
        values = [v.total.relative_error for v in self.scored_videos]
        return None if not values else sum(values) / len(values)  # type: ignore[arg-type]

    @property
    def total_absolute_error(self) -> int:
        return sum(v.total.absolute_error for v in self.videos)

    @property
    def failing_videos(self) -> tuple[str, ...]:
        limit = self.criteria.max_video_relative_error
        return tuple(v.video for v in self.scored_videos if v.total.relative_error > limit)  # type: ignore[operator]

    @property
    def passes_mean_criterion(self) -> bool | None:
        mean = self.mean_relative_error
        return None if mean is None else mean <= self.criteria.max_mean_relative_error

    @property
    def passes_per_video_criterion(self) -> bool | None:
        return None if not self.scored_videos else not self.failing_videos

    def _sum(self, name: str) -> int:
        return sum(getattr(v, name) for v in self.videos)

    @property
    def precision(self) -> float | None:
        tp = self._sum("true_positives")
        return _ratio(tp, tp + self._sum("false_positives"))

    @property
    def recall(self) -> float | None:
        tp = self._sum("true_positives")
        return _ratio(tp, tp + self._sum("missed"))

    def to_dict(self) -> Record:
        return {
            "system": self.system,
            "criteria": self.criteria.to_dict(),
            "video_count": len(self.videos),
            "scored_video_count": len(self.scored_videos),
            "mean_relative_error_pct": _round(self.mean_relative_error),
            "total_absolute_error": self.total_absolute_error,
            "predicted_total": sum(v.total.predicted for v in self.videos),
            "actual_total": sum(v.total.actual for v in self.videos),
            "true_positives": self._sum("true_positives"),
            "duplicates": self._sum("duplicates"),
            "spurious": self._sum("spurious"),
            "missed": self._sum("missed"),
            "precision": _round(self.precision, 4),
            "recall": _round(self.recall, 4),
            "f1": _round(_f1(self.precision, self.recall), 4),
            "failing_videos": list(self.failing_videos),
            "passes_mean_criterion": self.passes_mean_criterion,
            "passes_per_video_criterion": self.passes_per_video_criterion,
            "videos": [v.to_dict() for v in self.videos],
        }


def summarize(
    evaluations: Iterable[VideoEvaluation],
    *,
    system: str | None = None,
    criteria: AcceptanceCriteria | None = None,
) -> EvaluationSummary:
    items = tuple(evaluations)
    names = {v.system for v in items}
    if system is None:
        if len(names) > 1:
            raise ValueError("Les évaluations mélangent plusieurs systèmes.")
        system = next(iter(names), "inconnu")
    return EvaluationSummary(system, items, criteria or AcceptanceCriteria())


def compare_systems(system: EvaluationSummary, baseline: EvaluationSummary) -> Record:
    """Critère 6 : le système doit faire mieux que la baseline sur les mêmes vidéos."""
    if {v.video for v in system.videos} != {v.video for v in baseline.videos}:
        raise ValueError("La comparaison exige exactement les mêmes vidéos.")
    s_mean, b_mean = system.mean_relative_error, baseline.mean_relative_error
    return {
        "system": system.system,
        "baseline": baseline.system,
        "system_mean_relative_error_pct": _round(s_mean),
        "baseline_mean_relative_error_pct": _round(b_mean),
        "system_total_absolute_error": system.total_absolute_error,
        "baseline_total_absolute_error": baseline.total_absolute_error,
        "beats_baseline": None if s_mean is None or b_mean is None else s_mean < b_mean,
    }


# --------------------------------------------------------------------------- #
# Rapport lisible
# --------------------------------------------------------------------------- #


def _fmt(value: float | None, suffix: str = "", digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{suffix}"


def _verdict(value: bool | None) -> str:
    return "non évaluable" if value is None else ("✅ atteint" if value else "❌ non atteint")


def format_markdown_report(
    summaries: Sequence[EvaluationSummary],
    *,
    comparison: Mapping[str, object] | None = None,
    title: str = "Résultats d'évaluation du comptage",
) -> str:
    """Rend un rapport Markdown (tableaux par vidéo et critères)."""
    lines = [f"# {title}", ""]
    for summary in summaries:
        c = summary.criteria
        lines += [
            f"## Système `{summary.system}`",
            "",
            "| Vidéo | Réel | Compté | Erreur abs. | Erreur rel. | Précision | Rappel | Doublons | Fausses dét. | Manqués |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for v in summary.videos:
            lines.append(
                f"| {v.video} | {v.total.actual} | {v.total.predicted} | {v.total.absolute_error} "
                f"| {_fmt(v.total.relative_error, ' %')} | {_fmt(v.precision, '', 3)} | {_fmt(v.recall, '', 3)} "
                f"| {v.duplicates} | {v.spurious} | {v.missed} |"
            )
        lines += [
            "",
            f"- Erreur relative moyenne : **{_fmt(summary.mean_relative_error, ' %')}** "
            f"(cible ≤ {c.max_mean_relative_error:g} %) → {_verdict(summary.passes_mean_criterion)}",
            f"- Erreur par vidéo ≤ {c.max_video_relative_error:g} % → {_verdict(summary.passes_per_video_criterion)}"
            + (f" (échecs : {', '.join(summary.failing_videos)})" if summary.failing_videos else ""),
            f"- Précision / rappel des événements : {_fmt(summary.precision, '', 3)} / {_fmt(summary.recall, '', 3)}",
            "",
        ]
    if comparison is not None:
        beats = comparison.get("beats_baseline")
        lines += [
            "## Comparaison avec la baseline",
            "",
            f"- `{comparison['system']}` : {_fmt(comparison['system_mean_relative_error_pct'], ' %')} "  # type: ignore[arg-type]
            f"d'erreur relative moyenne, {comparison['system_total_absolute_error']} d'erreur absolue totale.",
            f"- `{comparison['baseline']}` : {_fmt(comparison['baseline_mean_relative_error_pct'], ' %')} "  # type: ignore[arg-type]
            f"d'erreur relative moyenne, {comparison['baseline_total_absolute_error']} d'erreur absolue totale.",
            f"- Meilleur que la baseline → {_verdict(beats)}",  # type: ignore[arg-type]
            "",
        ]
    return "\n".join(lines)
