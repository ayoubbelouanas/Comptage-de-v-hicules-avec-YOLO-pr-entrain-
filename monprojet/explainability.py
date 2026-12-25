"""Explications traçables des événements émis par le compteur."""
from dataclasses import asdict, dataclass

from .contracts import FrameResult
from .counter import CrossingEvent, LineCounter, Point


@dataclass(frozen=True, slots=True)
class Observation:
    frame_index: int
    point: Point
    signed_distance: float


@dataclass(frozen=True, slots=True)
class CrossingExplanation:
    event: CrossingEvent
    before: Observation | None
    after: Observation | None
    observed_class: str | None
    observed_confidence: float | None

    def to_dict(self) -> dict:
        return asdict(self)


class ExplainedCounter:
    """Observe les pistes et explique les événements du compteur existant."""

    def __init__(self, counter: LineCounter) -> None:
        self.counter = counter
        self.explanations: list[CrossingExplanation] = []
        self._last_seen: dict[int, int] = {}
        self._last_outside: dict[int, Observation] = {}

    def __call__(self, frame: FrameResult) -> None:
        config = self.counter.config
        previous = {}
        current = {}
        for vehicle in frame.tracked_vehicles:
            track_id = vehicle.track_id
            last_seen = self._last_seen.get(track_id)
            if last_seen is not None and frame.frame_index - last_seen > config.max_gap_frames + 1:
                self._last_outside.pop(track_id, None)
            previous[track_id] = self._last_outside.get(track_id)
            point = vehicle.reference_point
            observation = Observation(
                frame.frame_index, point, config.line.signed_distance(point)
            )
            current[track_id] = (observation, vehicle)
            self._last_seen[track_id] = frame.frame_index
            if abs(observation.signed_distance) > config.hysteresis_px:
                self._last_outside[track_id] = observation

        # Le compteur reste seul responsable de la décision de comptage.
        events = self.counter.update(frame)
        for event in events:
            observation, vehicle = current.get(event.track_id, (None, None))
            self.explanations.append(CrossingExplanation(
                event=event, before=previous.get(event.track_id), after=observation,
                observed_class=vehicle.class_name if vehicle else None,
                observed_confidence=vehicle.confidence if vehicle else None,
            ))
