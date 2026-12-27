"""Démarre une seule fois l'export des métriques, avant la première session Streamlit."""

import os
import sys

from streamlit.web import cli

from ui.monitoring import start_monitoring


def main() -> None:
    if port := os.getenv("METRICS_PORT"):
        start_monitoring(int(port))
    sys.argv = [
        "streamlit", "run", "ui/app.py",
        "--server.address=0.0.0.0", "--server.port=8501",
        "--server.headless=true", "--browser.gatherUsageStats=false",
    ]
    cli.main()


if __name__ == "__main__":
    main()
