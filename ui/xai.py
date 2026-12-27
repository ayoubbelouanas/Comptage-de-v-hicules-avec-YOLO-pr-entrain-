"""Preuves visuelles des passages, limitées pour maîtriser la mémoire."""
import cv2

from monprojet.explainability import ExplainedCounter, CrossingExplanation


class VisualExplainer:
    def __init__(self, counter, image_limit: int = 20) -> None:
        self.explainer = ExplainedCounter(counter)
        self.image_limit = image_limit
        self.images: dict[tuple[int, int], bytes] = {}
        self._preview = None

    def preview(self, index, frame) -> None:
        self._preview = (index, frame)

    def __call__(self, frame) -> None:
        start = len(self.explainer.explanations)
        self.explainer(frame)
        new = self.explainer.explanations[start:]
        if not new or self._preview is None or self._preview[0] != frame.frame_index:
            return
        vehicles = {vehicle.track_id: vehicle for vehicle in frame.tracked_vehicles}
        for explanation in new:
            if len(self.images) >= self.image_limit:
                break
            vehicle = vehicles.get(explanation.event.track_id)
            if vehicle is None:
                continue
            image = self._draw(self._preview[1], explanation, vehicle)
            ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok:
                key = (explanation.event.frame_index, explanation.event.track_id)
                self.images[key] = encoded.tobytes()
        self._preview = None

    def _draw(self, frame, explanation: CrossingExplanation, vehicle):
        image = frame.copy()
        line = self.explainer.counter.config.line
        start = tuple(round(v) for v in line.start)
        end = tuple(round(v) for v in line.end)
        cv2.line(image, start, end, (0, 220, 255), 3)
        x1, y1, x2, y2 = (round(v) for v in vehicle.bbox)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 0), 3)
        point = tuple(round(v) for v in vehicle.reference_point)
        cv2.circle(image, point, 6, (0, 220, 0), -1)
        if explanation.before:
            before = tuple(round(v) for v in explanation.before.point)
            cv2.arrowedLine(image, before, point, (255, 120, 0), 3, tipLength=0.2)
            cv2.circle(image, before, 5, (255, 120, 0), -1)
        text = f"ID {vehicle.track_id} {vehicle.class_name} {vehicle.confidence:.2f}"
        cv2.putText(image, text, (x1, max(18, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2, cv2.LINE_AA)
        height, width = image.shape[:2]
        if width > 800:
            image = cv2.resize(image, (800, round(height * 800 / width)))
        return image

    def result(self) -> dict:
        return {
            "line": self.explainer.counter.config.line.to_dict(),
            "hysteresis_px": self.explainer.counter.config.hysteresis_px,
            "events": [item.to_dict() for item in self.explainer.explanations],
            "images": self.images.copy(),
        }
