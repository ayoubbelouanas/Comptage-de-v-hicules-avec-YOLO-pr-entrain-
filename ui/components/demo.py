"""Aperçu public du tableau de bord avec des résultats synthétiques."""
import streamlit as st

from monprojet.counter import CountSummary, CrossingEvent
from monprojet.export import summary_to_csv
from ui import monitoring
from ui.components.dashboard import render_dashboard


def render_demo() -> None:
    st.info("Démonstration · données simulées, aucune inférence YOLO.")
    events = tuple(
        CrossingEvent(
            frame_index=i * 25, timestamp_seconds=float(i), track_id=i + 1,
            class_name=name, direction="in" if i % 2 == 0 else "out",
            position=(100.0, 100.0), line_name="demo",
        )
        for i, name in enumerate(("car", "car", "bus", "car", "truck", "motorcycle"))
    )
    summary = CountSummary("demo", ("in", "out"), events)
    render_dashboard(summary.to_dict())
    if monitoring.enabled and st.button("Envoyer une analyse simulée à Grafana"):
        with monitoring.analysis("demo") as analysis:
            analysis.events = events
        st.success("Six passages simulés enregistrés.")
        if analysis.trace_id:
            st.caption(f"Trace Tempo · {analysis.trace_id}")
    st.download_button("Télécharger le CSV simulé", summary_to_csv(summary),
                       "demo_count.csv", "text/csv")
