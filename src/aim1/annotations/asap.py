"""Read ASAP annotation XML files (CAMELYON16, CAMELYON17 and TIGER).

The coordinates are level-0 pixels of the slide, the same frame as Trident's
tile coordinates and tissue contours.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from shapely import make_valid
from shapely.geometry import Polygon


def _number(text: str) -> float:
    """A coordinate; 6 TIGER WSIROIS files write the decimals with a comma."""
    return float(text.replace(",", "."))


def read_asap(path: str | Path) -> dict[str, list[Polygon]]:
    """The polygons of each annotation group. Dots and polygons with fewer than
    three points are skipped."""
    groups: dict[str, list[Polygon]] = {}
    for a in ET.parse(path).getroot().iter("Annotation"):
        if a.get("Type") != "Polygon":
            continue
        points = sorted(((int(c.get("Order")), _number(c.get("X")), _number(c.get("Y"))) for c in a.iter("Coordinate")))
        if len(points) < 3:
            continue
        polygon = Polygon([(x, y) for _, x, y in points])
        groups.setdefault(a.get("PartOfGroup"), []).append(polygon if polygon.is_valid else make_valid(polygon))
    return groups
