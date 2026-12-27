"""Plateforme Streamlit de comptage de véhicules."""
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2
import streamlit as st

from monprojet import __version__
from monprojet.config import AppConfig, CLIPS_DIR, MODEL_PATH, PROJECT_ROOT, RESULTS_DIR
from monprojet.contracts import PipelineError
from monprojet.counter import CounterConfig, CountingLine, LineCounter
from monprojet.export import summary_to_csv
from monprojet.pipeline import process_video
from ui import monitoring
from ui.auth import require_access
from ui.components.dashboard import render_dashboard
from ui.components.demo import render_demo
from ui.components.explanations import render_explanations
from ui.device import cuda_name, resolve_device
from ui.video import browser_video, preferred_video_codec, read_preview, video_source
from ui.xai import VisualExplainer


def main() -> None:
    st.set_page_config(page_title="Vehicle Counting", page_icon="🚗", layout="wide")
    require_access()
    st.markdown("""
        <style>
        .vehicle-hero {
            background: linear-gradient(110deg, #12233f, #185b85);
            border-radius: 16px; padding: 1.6rem 2rem; color: #fff;
            margin-bottom: 1rem;
        }
        .vehicle-hero h1 { color: #fff; margin: 0; font-size: 2.25rem; }
        .vehicle-hero p { color: #d7eafa; margin: .35rem 0 0; }
        [data-testid="stMetric"] {
            background: rgba(127, 155, 190, .09);
            border: 1px solid rgba(127, 155, 190, .28);
            padding: .8rem 1rem; border-radius: 12px;
        }
        </style>
        <div class="vehicle-hero">
            <h1>Vehicle Counting</h1>
            <p>Analyse vidéo · YOLO26n · ByteTrack</p>
        </div>
    """, unsafe_allow_html=True)
    st.write("Importez une vidéo, placez la ligne de comptage et lancez l’analyse.")
    st.caption(f"Version {__version__}" if __version__ else "Version de développement")

    mode = st.sidebar.radio(
        "Mode", ["Analyse réelle", "Démonstration sans ressources"],
        index=0 if MODEL_PATH.is_file() else 1,
    )
    if mode == "Démonstration sans ressources":
        render_demo()
        return

    gpu = cuda_name()
    with st.sidebar:
        st.header("Configuration")
        choices = {"Automatique": "auto", "CPU": "cpu"}
        if gpu:
            choices["GPU NVIDIA"] = "cuda:0"
        device_choice = st.selectbox("Périphérique", list(choices))
        device = resolve_device(choices[device_choice], gpu)
        st.caption(f"Calcul utilisé · {gpu if device == 'cuda:0' else 'CPU'}")
        if not gpu:
            st.caption("Aucun GPU CUDA détecté par PyTorch.")
        profile_name = st.selectbox("Profil de résolution", ["Référence (640)", "Rapide (480)"])
        confidence = st.slider("Seuil de confiance", 0.0, 1.0, 0.25, 0.05)
        labels = {"Voiture": 2, "Moto": 3, "Bus": 5, "Camion": 7}
        classes = st.multiselect("Catégories", list(labels), default=list(labels))
        directions = {"Sens 1": "in", "Sens 2": "out"}
        selected_directions = st.multiselect(
            "Sens à compter", list(directions), default=list(directions)
        )
        st.subheader("Ligne virtuelle")
        st.caption("Coordonnées en pourcentage de l’image source. Le sens dépend de l’orientation.")
        x1 = st.slider("X début", 0, 100, 10)
        y1 = st.slider("Y début", 0, 100, 65)
        x2 = st.slider("X fin", 0, 100, 90)
        y2 = st.slider("Y fin", 0, 100, 65)
        annotated = st.checkbox("Générer la vidéo annotée", value=True)
        explain = st.checkbox("Conserver les explications XAI", value=True)

    st.subheader("1 · Source vidéo")
    clips = sorted(CLIPS_DIR.glob("*.mp4")) if CLIPS_DIR.is_dir() else []
    mode = st.radio("Source", ["Vidéo locale", "Importer un MP4"], horizontal=True,
                    index=0 if clips else 1)
    local_path = None
    upload = None
    if mode == "Vidéo locale":
        if not clips:
            st.info("Aucune vidéo locale disponible dans data/clips/.")
            return
        local_path = st.selectbox("Vidéo disponible", clips, format_func=lambda p: p.name)
    else:
        upload = st.file_uploader("Choisir un fichier MP4", type=["mp4"])
        if upload is None:
            return

    try:
        with video_source(upload, local_path) as video_path:
            info, frame = read_preview(video_path)
            w, h = info["width"], info["height"]
            start = (round(x1 / 100 * (w - 1)), round(y1 / 100 * (h - 1)))
            end = (round(x2 / 100 * (w - 1)), round(y2 / 100 * (h - 1)))
            a, b, c = st.columns(3)
            a.metric("Résolution", f"{w} × {h}")
            b.metric("Cadence", f"{info['fps']:.1f} FPS" if info["fps"] > 0 else "Inconnue")
            duration = info["duration"]
            c.metric("Durée", f"{duration:.1f} s" if duration is not None else "Inconnue")
            preview = frame.copy()
            cv2.line(preview, start, end, (0, 255, 255), max(2, w // 400))
            cv2.circle(preview, start, max(4, w // 200), (0, 180, 0), -1)
            cv2.circle(preview, end, max(4, w // 200), (0, 0, 255), -1)
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                     caption="Aperçu de la ligne · début vert, fin rouge",
                     width="stretch")

            if upload is not None:
                source_id = sha256(upload.getbuffer()).hexdigest()
            else:
                stat = local_path.stat()
                source_id = (str(local_path), stat.st_size, stat.st_mtime_ns)
            signature = (source_id, profile_name, device, confidence, tuple(classes),
                         tuple(selected_directions), start, end, annotated, explain)
            previous = st.session_state.get("vehicle_result")
            if previous and previous["signature"] != signature:
                del st.session_state["vehicle_result"]
                st.session_state.pop("xai_event", None)

            even_dimensions = w % 2 == 0 and h % 2 == 0
            valid = (
                bool(classes) and bool(selected_directions) and start != end
                and (not annotated or even_dimensions)
            )
            if annotated and not even_dimensions:
                st.warning(
                    "La vidéo annotée exige des dimensions paires. "
                    "Désactivez son export ou redimensionnez la source."
                )
            if not classes:
                st.warning("Sélectionnez au moins une catégorie.")
            if not selected_directions:
                st.warning("Sélectionnez au moins un sens.")
            if start == end:
                st.warning("Les deux points de la ligne doivent être différents.")
            if st.button("Lancer le traitement", type="primary", disabled=not valid):
                st.session_state.pop("vehicle_result", None)
                st.session_state.pop("xai_event", None)
                progress = st.progress(0)
                status = st.empty()
                last_update = [0.0]

                def update(event):
                    now = monotonic()
                    if now - last_update[0] >= 0.25 or event.stop_reason:
                        if event.percentage is not None:
                            progress.progress(max(0, min(100, int(event.percentage))))
                        status.write(f"{event.processed_frames} images traitées")
                        last_update[0] = now

                profile = (
                    "vision_cpu.toml" if profile_name.startswith("Référence")
                    else "vision_cpu_fast.toml"
                )
                base = AppConfig.from_toml(PROJECT_ROOT / "configs" / profile)
                RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix="ui-", dir=RESULTS_DIR) as directory:
                    output = Path(directory) / "annotated.mp4" if annotated else None
                    codec = preferred_video_codec(Path(directory), w, h, info["fps"]) if annotated else "mp4v"
                    config = replace(base, video_path=video_path, output_path=output, device=device,
                                     confidence_threshold=confidence, annotate=annotated,
                                     vehicle_classes=tuple(labels[name] for name in classes), fourcc=codec)
                    counter = LineCounter(CounterConfig(
                        line=CountingLine(start, end),
                        allowed_directions=tuple(directions[name] for name in selected_directions),
                    ))
                    xai = VisualExplainer(counter) if explain else None
                    with monitoring.analysis("yolo") as analysis:
                        with monitoring.stage("yolo.bytetrack"):
                            report = process_video(
                                config, tracking=True, on_frame=xai if xai else counter,
                                on_progress=update, on_preview=xai.preview if xai else None,
                            )
                        summary = counter.summary()
                        analysis.events = summary.events
                        analysis.processed_frames = report.processed_frames
                        with monitoring.stage("video.export"):
                            video_bytes, web_ready = (
                                browser_video(report.output_path, codec == "avc1")
                                if report.output_path else (None, False)
                            )
                    st.session_state["vehicle_result"] = {
                        "trace_id": analysis.trace_id,
                        "signature": signature, "summary": summary.to_dict(),
                        "csv": summary_to_csv(summary), "video": video_bytes,
                        "web_ready": web_ready, "fps": report.processing_fps, "device": device,
                        "xai": xai.result() if xai else None,
                    }
                status.empty()
                st.success("Traitement terminé.")
    except (PipelineError, ValueError, OSError) as error:
        message = f"{error.stage} · {error.message}" if isinstance(error, PipelineError) else str(error)
        st.error(f"Traitement impossible · {message}")
        if device == "cuda:0":
            st.info("En cas d’erreur CUDA, essayez le périphérique CPU ou vérifiez le pilote NVIDIA.")
        return

    result = st.session_state.get("vehicle_result")
    if result:
        render_dashboard(result["summary"])
        if result.get("trace_id"):
            st.caption(f"Trace Tempo · {result['trace_id']}")
        if result["fps"] is not None:
            st.caption(f"Débit de traitement : {result['fps']:.1f} images/s · {result['device']}")
        st.download_button("Télécharger le CSV", result["csv"], "vehicle_count.csv", "text/csv")
        if result["video"]:
            st.subheader("Vidéo annotée")
            if result["web_ready"]:
                st.video(result["video"])
            else:
                st.warning(
                    "FFmpeg indisponible ou conversion échouée. "
                    "Le MP4 original reste téléchargeable."
                )
            st.download_button("Télécharger la vidéo", result["video"], "annotated.mp4", "video/mp4")
        if result.get("xai") is not None:
            render_explanations(result["xai"])


if __name__ == "__main__":
    main()
