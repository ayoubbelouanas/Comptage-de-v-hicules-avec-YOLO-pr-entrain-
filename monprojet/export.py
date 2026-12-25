"""Export CSV des passages agrégés."""
import csv
from io import StringIO

from .counter import CountSummary


def summary_to_csv(summary: CountSummary) -> bytes:
    """Produit un CSV UTF-8 avec BOM, compatible avec les tableurs."""
    buffer = StringIO(newline="")
    writer = csv.DictWriter(
        buffer, fieldnames=["line_name", "class_name", "direction", "count"]
    )
    writer.writeheader()
    writer.writerows(summary.to_rows())
    return buffer.getvalue().encode("utf-8-sig")
