"""Présentation des preuves de comptage."""
import json

import streamlit as st


def render_explanations(result: dict) -> None:
    st.divider()
    st.subheader("Explication des passages · XAI")
    events = result["events"]
    st.caption(
        "Explication des règles de suivi et de franchissement. "
        "Le score est celui de l’observation YOLO, sans garantie de justesse."
    )
    if not events:
        st.info("Aucun passage émis par le compteur pour cette configuration.")
    else:
        index = st.selectbox(
            "Passage à examiner", range(len(events)),
            format_func=lambda i: (
                f"#{i + 1} · piste {events[i]['event']['track_id']} · "
                f"{events[i]['event']['timestamp_seconds']:.2f} s"
            ),
            key="xai_event",
        )
        item = events[index]
        event = item["event"]
        st.write(
            f"Piste {event['track_id']} · catégorie retenue {event['class_name']} · "
            f"sens {event['direction']} · image {event['frame_index']}"
        )
        st.write(
            "Le compteur a émis ce passage après un changement de côté "
            "du segment de comptage, hors de la bande d’hystérésis."
        )
        if item["before"] and item["after"]:
            before, after = item["before"], item["after"]
            st.write(
                f"Point précédent {tuple(before['point'])} "
                f"(distance signée {before['signed_distance']:.1f} px), "
                f"point courant {tuple(after['point'])} "
                f"(distance signée {after['signed_distance']:.1f} px)."
            )
        if item["observed_confidence"] is not None:
            st.caption(
                f"Observation courante · {item['observed_class']} · "
                f"score {item['observed_confidence']:.2f}. "
                "La catégorie retenue par le compteur utilise un vote pondéré."
            )
        image = result["images"].get((event["frame_index"], event["track_id"]))
        if image:
            st.image(image, caption="Vert : piste et point courant · bleu : déplacement · jaune : ligne",
                     width="stretch")
        else:
            st.caption("Aucune image conservée pour ce passage.")
    data = {key: value for key, value in result.items() if key != "images"}
    st.download_button(
        "Télécharger les explications JSON",
        json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"),
        "count_explanations.json", "application/json",
    )
