"""Tests for the real jaguar Parquet loader (Phase 3 deliverable).

The pure helpers run without pyarrow; the end-to-end Parquet test skips
gracefully when pyarrow is not installed (matching the optional-dependency
convention used for torch in test_losses.py / test_embeddings.py).
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.real_data import (
    decode_image_bytes,
    describe_dataset,
    discover_parquet_files,
    identity_counts,
    load_jaguar_dataset,
    safe_label,
)


def _jpeg_bytes(color=(120, 80, 40)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="JPEG")
    return buf.getvalue()


class TestPureHelpers:
    def test_identity_counts_descending(self):
        assert identity_counts(["B", "A", "B", "C", "B", "A"]) == {
            "B": 3,
            "A": 2,
            "C": 1,
        }

    def test_safe_label_sanitizes_names(self):
        assert safe_label("Ousado") == "Ousado"
        assert safe_label("Jaguar / A.B") == "Jaguar_A_B"
        assert safe_label("...") == "unknown"

    def test_decode_image_bytes_accepts_struct_and_raw(self):
        raw = _jpeg_bytes()
        assert decode_image_bytes({"bytes": raw, "path": None}) == raw
        assert decode_image_bytes(raw) == raw
        assert decode_image_bytes(bytearray(raw)) == raw

    def test_decode_image_bytes_rejects_garbage(self):
        with pytest.raises(ValueError):
            decode_image_bytes({"bytes": None})
        with pytest.raises(ValueError):
            decode_image_bytes(12345)

    def test_discover_parquet_files_sorted(self, tmp_path):
        assert discover_parquet_files(tmp_path) == []
        for name in ("cropped_head-00001-of-00002.parquet", "cropped_head-00000-of-00002.parquet"):
            (tmp_path / name).write_bytes(b"placeholder")
        (tmp_path / "cropped_body-00000-of-00001.parquet").write_bytes(b"other")
        found = discover_parquet_files(tmp_path)
        assert [p.name for p in found] == [
            "cropped_head-00000-of-00002.parquet",
            "cropped_head-00001-of-00002.parquet",
        ]


class TestParquetLoading:
    def _write_shards(self, tmp_path):
        pq = pytest.importorskip("pyarrow")
        import pyarrow.parquet as pq_file

        rows = [
            ("00000.jpg", "Marcela", {"bytes": _jpeg_bytes((200, 10, 10)), "path": None}),
            ("00001.jpg", "Marcela", {"bytes": _jpeg_bytes((190, 20, 20)), "path": None}),
            ("00002.jpg", "Marcela", {"bytes": _jpeg_bytes((180, 30, 30)), "path": None}),
            ("00003.jpg", "Kasimir", {"bytes": _jpeg_bytes((10, 10, 200)), "path": None}),
        ]
        table = pq.table(
            {
                "filename": [r[0] for r in rows],
                "label": [r[1] for r in rows],
                "image": [r[2] for r in rows],
            }
        )
        shard = tmp_path / "cropped_head-00000-of-00001.parquet"
        pq_file.write_table(table, shard)
        return [shard]

    def test_loads_images_and_labels(self, tmp_path):
        shards = self._write_shards(tmp_path)
        ds = load_jaguar_dataset(shards, tmp_path / "images")
        assert len(ds) == 4
        assert ds.identity_counts == {"Marcela": 3, "Kasimir": 1}
        assert ds.long_tail_ratio == 3.0
        assert [p for p in ds.filenames] == ["00000.jpg", "00001.jpg", "00002.jpg", "00003.jpg"]
        for path in ds.image_paths:
            assert Path(path).exists()
            assert Path(path).read_bytes().startswith(b"\xff\xd8")  # JPEG SOI
        summary = describe_dataset(ds)
        assert summary["n_images"] == 4
        assert summary["n_identities"] == 2
        assert summary["head_identity"] == "Marcela"
        assert summary["tail_identity"] == "Kasimir"

    def test_cache_is_idempotent(self, tmp_path):
        shards = self._write_shards(tmp_path)
        cache = tmp_path / "images"
        ds1 = load_jaguar_dataset(shards, cache)
        first_mtime = {p: Path(p).stat().st_mtime_ns for p in ds1.image_paths}
        ds2 = load_jaguar_dataset(shards, cache)
        assert ds2.image_paths == ds1.image_paths
        assert {p: Path(p).stat().st_mtime_ns for p in ds2.image_paths} == first_mtime

    def test_max_per_identity_cap(self, tmp_path):
        shards = self._write_shards(tmp_path)
        ds = load_jaguar_dataset(shards, tmp_path / "images", max_per_identity=2)
        assert ds.identity_counts == {"Marcela": 2, "Kasimir": 1}
        assert ds.long_tail_ratio == 2.0

    def test_invalid_arguments_raise(self, tmp_path):
        with pytest.raises(ValueError):
            load_jaguar_dataset([], tmp_path / "images")
        shards = self._write_shards(tmp_path)
        with pytest.raises(ValueError):
            load_jaguar_dataset(shards, tmp_path / "images", max_per_identity=0)
