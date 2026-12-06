"""Minimal, dependency-free reader for polygon shapefiles (type 5) and DBF."""

from __future__ import annotations

import collections
import struct

import numpy as np


def read_dbf(path, encoding: str = "utf-8") -> list[dict[str, str]]:
    with open(path, "rb") as stream:
        header = stream.read(32)
        count, header_length, record_length = struct.unpack("<IHH", header[4:12])
        fields = []
        while True:
            descriptor = stream.read(32)
            if descriptor[0] == 0x0D:
                break
            name = descriptor[:11].split(b"\0")[0].decode("ascii")
            fields.append((name, descriptor[16]))
        stream.seek(header_length)
        records = []
        for _ in range(count):
            raw = stream.read(record_length)
            position, record = 1, {}
            for name, length in fields:
                record[name] = raw[position:position + length].decode(encoding, "replace").strip()
                position += length
            records.append(record)
    return records


def read_shapes(path, wanted: set[int] | None = None) -> list[tuple | None]:
    """Return ``(bbox, [ring arrays Nx2])`` per record (``None`` if skipped)."""
    shapes = []
    with open(path, "rb") as stream:
        stream.seek(100)
        index = 0
        while True:
            header = stream.read(8)
            if len(header) < 8:
                break
            _, content_length = struct.unpack(">ii", header)
            content = stream.read(content_length * 2)
            shape_type = struct.unpack("<i", content[:4])[0]
            if (wanted is not None and index not in wanted) or shape_type == 0:
                shapes.append(None)
                index += 1
                continue
            bbox = struct.unpack("<4d", content[4:36])
            parts_count, points_count = struct.unpack("<ii", content[36:44])
            parts = struct.unpack(f"<{parts_count}i", content[44:44 + 4 * parts_count])
            start = 44 + 4 * parts_count
            points = np.frombuffer(content[start:start + 16 * points_count], dtype="<f8").reshape(-1, 2)
            bounds = list(parts) + [points_count]
            shapes.append((bbox, [points[bounds[k]:bounds[k + 1]] for k in range(parts_count)]))
            index += 1
    return shapes


def derive_borders(records, shapes, group_field: str) -> dict[str, np.ndarray]:
    """State and national borders from municipal polygons.

    A segment used by a single polygon is a national border or coastline; a
    segment used by two polygons of different groups is a state border.
    """
    def key(a, b):
        a, b = (round(a[0], 6), round(a[1], 6)), (round(b[0], 6), round(b[1], 6))
        return (a, b) if a < b else (b, a)

    by_group, overall = collections.Counter(), collections.Counter()
    for record, shape in zip(records, shapes):
        if shape is None:
            continue
        group = record.get(group_field, "")
        for ring in shape[1]:
            for a, b in zip(ring[:-1], ring[1:]):
                segment = key(a, b)
                overall[segment] += 1
                by_group[(group, segment)] += 1
    state_edges = {segment for (_, segment), count in by_group.items() if count == 1}
    return {
        "state": np.array([segment for segment in state_edges if overall[segment] > 1], dtype=np.float32),
        "national": np.array([segment for segment, count in overall.items() if count == 1], dtype=np.float32),
    }
