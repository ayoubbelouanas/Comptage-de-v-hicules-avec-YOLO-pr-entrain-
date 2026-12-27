"""Affichage des résultats de comptage."""
import pandas as pd
import streamlit as st


def render_dashboard(summary: dict) -> None:
    st.divider()
    st.subheader("Résultats du comptage")
    total, incoming, outgoing = st.columns(3)
    total.metric("Passages totaux", summary["total"])
    incoming.metric("Sens 1", summary["by_direction"]["in"])
    outgoing.metric("Sens 2", summary["by_direction"]["out"])
    st.caption("Passages de ligne détectés. Les sens dépendent de l’orientation de la ligne.")
    categories, directions, details = st.tabs(["Par catégorie", "Par sens", "Détail"])
    with categories:
        chart = pd.DataFrame.from_dict(summary["by_class"], orient="index", columns=["Passages"])
        st.bar_chart(chart)
    with directions:
        chart = pd.DataFrame(
            {"Passages": [summary["by_direction"]["in"], summary["by_direction"]["out"]]},
            index=["Sens 1", "Sens 2"],
        )
        st.bar_chart(chart)
    with details:
        rows = [
            {"Catégorie": category, "Sens 1": counts["in"], "Sens 2": counts["out"]}
            for category, counts in summary["by_class_and_direction"].items()
        ]
        st.dataframe(rows, hide_index=True, width="stretch")
