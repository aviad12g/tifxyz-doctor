from __future__ import annotations

import json
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, TiffImagePlugin

from tifxyz_doctor.audit import AuditConfig, audit_mesh, public_report
from tifxyz_doctor.integrity import (
    TIFF_TAG_IMAGE_SOURCE_DATA,
    audit_tifxyz_integrity,
    dumps_integrity_report,
    inspect_tiff_layers,
    parse_tiff_8bimlayr,
)
from tifxyz_doctor.io import TifxyzData
from tifxyz_doctor.uv_injectivity import (
    UVInjectivityError,
    _candidate_pairs,
    triangulate_valid_cells,
    triangulate_valid_grid,
    uv_injectivity,
)


def _write_tiff(
    path: Path,
    array: np.ndarray,
    *,
    tag_37724: bytes | None = None,
) -> None:
    image = Image.fromarray(array)
    if tag_37724 is None:
        image.save(path, format="TIFF")
        return
    tiffinfo = TiffImagePlugin.ImageFileDirectory_v2()
    tiffinfo[TIFF_TAG_IMAGE_SOURCE_DATA] = tag_37724
    image.save(path, format="TIFF", tiffinfo=tiffinfo)


def _build_8bimlayr(
    layer_specs: list[tuple[tuple[int, int, int, int], bool, int]],
    *,
    negative_count: bool = False,
    pad_byte: bool = False,
) -> bytes:
    """Build a synthetic Adobe Photoshop 8BIMLayr TIFF tag 37724 payload.

    Each item in ``layer_specs`` is ``(bounds_tlbr, visible, extra_len)``.
    """
    records = bytearray()
    payload_len = 0
    for bounds_tlbr, visible, extra_len in layer_specs:
        top, left, bottom, right = bounds_tlbr
        # Single channel with minimum valid compressed payload length (2 bytes).
        records.extend(struct.pack(">iiiiH", top, left, bottom, right, 1))
        records.extend(struct.pack(">hI", 0, 2))
        payload_len += 2
        flags = 0x00 if visible else 0x02
        blend_record = (
            b"8BIM"
            + b"norm"
            + bytes([255, 0, flags, 0])
            + struct.pack(">I", extra_len)
            + (b"\x00" * extra_len)
        )
        records.extend(blend_record)
    channel_data = b"\x00" * payload_len
    trailer = b"\x00" if pad_byte else b""
    signed_count = -len(layer_specs) if negative_count else len(layer_specs)
    block_body = struct.pack(">h", signed_count) + bytes(records) + channel_data + trailer
    magic = b"Adobe Photoshop Document Data Block\x008BIMLayr"
    return magic + struct.pack(">I", len(block_body)) + block_body


def _make_surface(
    root: Path,
    *,
    height: int = 3,
    width: int = 4,
    x_tag_37724: bytes | None = None,
    mask_tif: np.ndarray | None = None,
) -> Path:
    surface = root / "surface"
    surface.mkdir()
    rows, cols = np.indices((height, width), dtype=np.float32)
    _write_tiff(surface / "x.tif", cols, tag_37724=x_tag_37724)
    _write_tiff(surface / "y.tif", rows)
    _write_tiff(surface / "z.tif", np.full((height, width), 10.0, dtype=np.float32))
    metadata = {
        "uuid": "synthetic-u17",
        "format": "tifxyz",
        "type": "seg",
        "scale": [1.0, 1.0],
        "bbox": [[0.0, 0.0, 10.0], [float(width - 1), float(height - 1), 10.0]],
    }
    (surface / "meta.json").write_text(json.dumps(metadata), encoding="utf-8")
    if mask_tif is not None:
        _write_tiff(surface / "mask.tif", mask_tif)
    return surface


def _plane(
    height: int = 6,
    width: int = 7,
    *,
    valid: np.ndarray | None = None,
) -> TifxyzData:
    rows, cols = np.indices((height, width), dtype=np.float64)
    coordinates = np.stack([cols, rows, np.full_like(rows, 10.0)], axis=-1)
    effective_valid = np.ones((height, width), dtype=bool) if valid is None else valid
    return TifxyzData(
        path=Path("/synthetic/plane"),
        coordinates=coordinates,
        valid=effective_valid,
        metadata={"uuid": "synthetic-plane", "scale": [1.0, 1.0]},
        explicit_mask=None,
    )


def _codes(report: dict[str, object]) -> set[str]:
    return {
        str(finding["code"])
        for finding in report["findings"]  # type: ignore[index]
    }


class ExactUVInjectivityTests(unittest.TestCase):
    def test_empty_faces_is_unavailable_and_strict_json(self) -> None:
        faces = np.zeros((0, 3), dtype=np.int64)
        uv = np.zeros((0, 2), dtype=np.float64)

        result = uv_injectivity(faces, uv)

        self.assertFalse(result.available)
        self.assertIsNone(result.n_triangles)
        json.dumps(result.as_dict(), allow_nan=False)

    def test_clean_grid_triangulation_both_diagonals(self) -> None:
        valid = np.ones((4, 5), dtype=bool)
        for diagonal in ("official", "alternate"):
            faces, vertex_rc = triangulate_valid_grid(valid, diagonal=diagonal)
            uv = np.stack([vertex_rc[:, 1], vertex_rc[:, 0]], axis=1).astype(np.float64)
            result = uv_injectivity(faces, uv)

            self.assertTrue(result.available)
            self.assertEqual(result.n_triangles, 24)
            self.assertEqual(result.n_flipped, 0)
            self.assertEqual(result.n_degenerate, 0)
            self.assertEqual(result.n_nonadjacent_overlapping_pairs, 0)
            self.assertEqual(result.n_adjacent_overlapping_pairs, 0)
            self.assertEqual(result.total_uv_area, 12.0)
            self.assertEqual(result.overlap_area_total, 0.0)
            self.assertEqual(result.overlap_area_fraction, 0.0)
            json.dumps(result.as_dict(), allow_nan=False)

    def test_flipped_triangle_and_adjacent_foldover(self) -> None:
        # Quad (0,0)-(1,0)-(0,1)-(-1,1) under official split folds across the shared
        # diagonal (adjacent overlap; overlap_area_total sums non-adjacent pairs only).
        uv = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [-1.0, 1.0],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64)

        result = uv_injectivity(faces, uv)

        self.assertEqual(result.n_flipped, 1)
        self.assertEqual(result.n_degenerate, 0)
        self.assertEqual(result.n_adjacent_overlapping_pairs, 1)
        self.assertEqual(result.n_nonadjacent_overlapping_pairs, 0)
        self.assertEqual(result.adjacent_overlapping_pairs, ((0, 1),))
        self.assertEqual(result.total_uv_area, 1.0)
        self.assertEqual(result.overlap_area_total, 0.0)
        json.dumps(result.as_dict(), allow_nan=False)

    def test_near_collinear_orientation_matches_exact_fraction_oracle(self) -> None:
        # Float64 detl - detr suffers catastrophic cancellation here; exact Fraction
        # resolves positive, negative, and strictly collinear cases identically.
        base = 1.0
        eps = 2.0**-26
        tiny = 2.0**-52
        cases = [
            (
                np.array(
                    [
                        [base, base],
                        [base + eps, base + eps],
                        [base + 2.0 * eps, base + 2.0 * eps],
                    ],
                    dtype=np.float64,
                ),
                (0, 1),
            ),
            (
                np.array(
                    [
                        [base, base],
                        [base + eps, base + eps],
                        [base + 2.0 * eps, base + 2.0 * eps + tiny],
                    ],
                    dtype=np.float64,
                ),
                (0, 0),
            ),
            (
                np.array(
                    [
                        [base, base],
                        [base + eps, base + eps],
                        [base + 2.0 * eps + tiny, base + 2.0 * eps],
                    ],
                    dtype=np.float64,
                ),
                (1, 0),
            ),
            (
                np.array(
                    [
                        [1.0, 1.0],
                        [1.0 + 1e-8, 1.0 + 1e-8],
                        [1.0 + 2e-8, 1.0 + 2e-8],
                    ],
                    dtype=np.float64,
                ),
                None,
            ),
        ]
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        for uv, expected in cases:
            pa, pb, pc = ((Fraction(float(p[0])), Fraction(float(p[1]))) for p in uv)
            exact_det = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (
                pc[0] - pa[0]
            )
            oracle = (int(exact_det < 0), int(exact_det == 0))
            if expected is not None:
                self.assertEqual(oracle, expected)
            result = uv_injectivity(faces, uv)
            self.assertEqual((result.n_flipped, result.n_degenerate), oracle)
            json.dumps(result.as_dict(), allow_nan=False)

    def test_global_nonadjacent_overlap_area_and_tolerance(self) -> None:
        # Two disjoint unit squares overlapping on [0.5, 1.0] x [0.5, 1.0] -> area 0.25.
        uv = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [1.0, 1.0],
                [0.5, 0.5],
                [1.5, 0.5],
                [0.5, 1.5],
                [1.5, 1.5],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 1, 2],
                [1, 3, 2],
                [4, 5, 6],
                [5, 7, 6],
            ],
            dtype=np.int64,
        )

        exact = uv_injectivity(faces, uv)
        self.assertEqual(exact.n_flipped, 0)
        self.assertEqual(exact.n_degenerate, 0)
        self.assertEqual(exact.n_adjacent_overlapping_pairs, 0)
        self.assertEqual(exact.n_nonadjacent_overlapping_pairs, 1)
        self.assertEqual(exact.overlapping_pairs, ((1, 2),))
        self.assertEqual(exact.total_uv_area, 2.0)
        self.assertEqual(exact.overlap_area_total, 0.25)
        self.assertEqual(exact.overlap_area_fraction, 0.125)

        capped = uv_injectivity(faces, uv, max_listed_pairs=0)
        self.assertEqual(capped.n_nonadjacent_overlapping_pairs, 1)
        self.assertEqual(capped.overlapping_pairs, ())

        tolerated = uv_injectivity(faces, uv, area_tol=Fraction(1, 4))
        self.assertEqual(tolerated.n_nonadjacent_overlapping_pairs, 0)
        self.assertEqual(tolerated.overlap_area_total, 0.0)

        # Grid broad-phase matches brute-force candidate pairs identically.
        grid_pairs = sorted(map(tuple, _candidate_pairs(faces, uv, broad_phase="grid").tolist()))
        brute_pairs = sorted(map(tuple, _candidate_pairs(faces, uv, broad_phase="brute").tolist()))
        self.assertEqual(grid_pairs, brute_pairs)

    def test_validation_rejects_malformed_inputs(self) -> None:
        valid_faces = np.array([[0, 1, 2]], dtype=np.int64)
        valid_uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        with self.assertRaises(UVInjectivityError):
            uv_injectivity(valid_faces, np.array([[0.0, 0.0], [np.nan, 0.0], [0.0, 1.0]]))
        with self.assertRaises(UVInjectivityError):
            uv_injectivity(np.array([[0, 1, 3]], dtype=np.int64), valid_uv)
        with self.assertRaises(UVInjectivityError):
            uv_injectivity(valid_faces, valid_uv, area_tol=True)
        with self.assertRaises(UVInjectivityError):
            uv_injectivity(valid_faces, valid_uv, max_listed_pairs=-1)
        with self.assertRaises(UVInjectivityError):
            uv_injectivity(valid_faces, valid_uv * (2.0**501))
        with self.assertRaises(UVInjectivityError):
            triangulate_valid_cells(np.ones((1, 1), dtype=bool), diagonal="bad")


class AuditUVInjectivityIntegrationTests(unittest.TestCase):
    def test_clean_reflected_and_yz_planes_have_zero_uv_flips(self) -> None:
        clean = audit_mesh(_plane())
        self.assertNotIn("_arrays", public_report(clean))
        uv = public_report(clean)["uv_injectivity"]
        self.assertTrue(uv["available"])
        self.assertEqual(uv["projection"], "xy")
        self.assertFalse(uv["subsampled"])
        self.assertEqual(uv["sample_stride"], 1)
        self.assertEqual(uv["n_flipped"], 0)
        self.assertEqual(uv["n_degenerate"], 0)
        self.assertEqual(uv["n_nonadjacent_overlapping_pairs"], 0)
        self.assertEqual(uv["n_adjacent_overlapping_pairs"], 0)
        self.assertEqual(uv["total_uv_area"], 30.0)
        json.dumps(public_report(clean), allow_nan=False)

        reflected_data = _plane()
        reflected_data.coordinates[..., 0] *= -1.0
        reflected = audit_mesh(reflected_data)["uv_injectivity"]
        self.assertEqual(reflected["projection"], "xy_flipped_y")
        self.assertEqual(reflected["n_flipped"], 0)
        self.assertEqual(reflected["n_adjacent_overlapping_pairs"], 0)

        rows, cols = np.indices((4, 5), dtype=np.float64)
        yz_coords = np.stack([np.full_like(rows, 10.0), cols, rows], axis=-1)
        yz_data = TifxyzData(
            path=Path("/synthetic/yz"),
            coordinates=yz_coords,
            valid=np.ones((4, 5), dtype=bool),
            metadata={"uuid": "yz"},
            explicit_mask=None,
        )
        yz = audit_mesh(yz_data)["uv_injectivity"]
        self.assertEqual(yz["projection"], "yz")
        self.assertEqual(yz["n_flipped"], 0)
        self.assertEqual(yz["n_nonadjacent_overlapping_pairs"], 0)

    def test_folded_quad_and_bounded_subsampling_are_deterministic_and_json_safe(self) -> None:
        folded = _plane(2, 2)
        folded.coordinates[1, 1] = (-1.0, 1.0, 10.0)
        uv = audit_mesh(folded)["uv_injectivity"]
        self.assertTrue(uv["available"])
        self.assertEqual(uv["n_flipped"], 1)
        self.assertEqual(uv["n_adjacent_overlapping_pairs"], 1)

        large = _plane(12, 12)
        cfg = AuditConfig(max_uv_injectivity_cells=4, max_uv_injectivity_pairs=2)
        first = public_report(audit_mesh(large, cfg))
        second = public_report(audit_mesh(large, cfg))
        self.assertEqual(first, second)
        self.assertTrue(first["uv_injectivity"]["subsampled"])
        self.assertGreaterEqual(first["uv_injectivity"]["sample_stride"], 2)
        self.assertLessEqual(first["uv_injectivity"]["sampled_cells"], 4)
        json.dumps(first, allow_nan=False)

        disabled = public_report(audit_mesh(large, AuditConfig(max_uv_injectivity_cells=0)))
        self.assertFalse(disabled["uv_injectivity"]["available"])
        self.assertEqual(disabled["uv_injectivity"]["reason"], "disabled")
        json.dumps(disabled, allow_nan=False)

        huge = _plane(2, 2)
        huge.coordinates[:] *= 2.0**501
        huge_report = public_report(audit_mesh(huge))
        self.assertFalse(huge_report["uv_injectivity"]["available"])
        self.assertIsNotNone(huge_report["uv_injectivity"]["reason"])
        json.dumps(huge_report["uv_injectivity"], allow_nan=False)

        with_nan = _plane(4, 4)
        with_nan.coordinates[2, 2] = np.nan
        nan_report = public_report(audit_mesh(with_nan))
        self.assertTrue(nan_report["uv_injectivity"]["available"])
        json.dumps(nan_report, allow_nan=False)


class MaskPngContractTests(unittest.TestCase):
    def test_matching_mask_png_and_mask_tif_passes(self) -> None:
        mask = np.full((3, 4), 255, dtype=np.uint8)
        mask[0, 0] = 0
        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), mask_tif=mask)
            Image.fromarray(mask, mode="L").save(surface / "mask.png", format="PNG")
            report = audit_tifxyz_integrity(surface)

        self.assertEqual(report["status"], "pass")
        self.assertTrue(report["files"]["optional_mask_png"])
        self.assertTrue(report["mask_png"]["shape_matches_x"])
        self.assertEqual(report["mask_png"]["mask_tif_disagreement_count"], 0)
        json.loads(dumps_integrity_report(report))

    def test_mask_png_flags_missing_mask_tif_mismatch_dtype_and_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp))
            # Integer-multiple shape mismatch and no mask.tif.
            big_mask = np.full((6, 8), 255, dtype=np.uint8)
            Image.fromarray(big_mask, mode="L").save(surface / "mask.png", format="PNG")
            report = audit_tifxyz_integrity(surface)

        self.assertEqual(report["status"], "warning")
        self.assertEqual(report["mask_png"]["shape_relation"], "integer_multiple")
        self.assertEqual(report["mask_png"]["scale_factors_yx"], [2, 2])
        self.assertFalse(report["mask_png"]["shape_matches_x"])
        self.assertTrue(
            {"mask-png-without-mask-tif", "mask-png-shape-mismatch"}.issubset(_codes(report))
        )

        # Verify x.tif shape mismatch is checked even when y.tif is missing.
        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp))
            (surface / "y.tif").unlink()
            Image.fromarray(np.full((2, 2), 255, dtype=np.uint8), mode="L").save(
                surface / "mask.png", format="PNG"
            )
            missing_y = audit_tifxyz_integrity(surface)
        self.assertIn("mask-png-shape-mismatch", _codes(missing_y))
        self.assertIn("mask-png-without-mask-tif", _codes(missing_y))

        # Non-uint8 dtype, RGB mode, palette mode, intermediate values, and mask.tif disagreement.
        tif_mask = np.full((3, 4), 255, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), mask_tif=tif_mask)
            Image.fromarray(np.full((3, 4), 255, dtype=np.uint16)).save(
                surface / "mask.png", format="PNG"
            )
            dtype_report = audit_tifxyz_integrity(surface)
        self.assertIn("mask-png-dtype-nonstandard", _codes(dtype_report))

        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), mask_tif=tif_mask)
            Image.fromarray(np.full((3, 4, 3), 255, dtype=np.uint8), mode="RGB").save(
                surface / "mask.png", format="PNG"
            )
            rgb_report = audit_tifxyz_integrity(surface)
        self.assertIn("mask-png-not-2d", _codes(rgb_report))

        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), mask_tif=tif_mask)
            pal = Image.fromarray(np.full((3, 4), 255, dtype=np.uint8), mode="P")
            pal.save(surface / "mask.png", format="PNG")
            pal_report = audit_tifxyz_integrity(surface)
        self.assertIn("mask-png-mode-nonstandard", _codes(pal_report))

        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), mask_tif=tif_mask)
            gray = np.full((3, 4), 255, dtype=np.uint8)
            gray[1, 1] = 127
            gray[0, 0] = 0
            Image.fromarray(gray, mode="L").save(surface / "mask.png", format="PNG")
            gray_report = audit_tifxyz_integrity(surface)
        self.assertIn("mask-png-nonbinary-values", _codes(gray_report))
        self.assertIn("mask-png-mask-tif-disagreement", _codes(gray_report))
        self.assertEqual(gray_report["mask_png"]["mask_tif_disagreement_count"], 1)

        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), mask_tif=tif_mask)
            (surface / "mask.png").write_bytes(b"corrupt-png")
            corrupt_report = audit_tifxyz_integrity(surface)
        self.assertIn("mask-png-unreadable", _codes(corrupt_report))
        json.dumps(corrupt_report, allow_nan=False)


class Adobe8BIMLayrTagTests(unittest.TestCase):
    def test_visible_and_hidden_layers_parsed_via_pillow(self) -> None:
        visible_tag = _build_8bimlayr([((0, 0, 3, 4), True, 0)])
        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), x_tag_37724=visible_tag)
            parsed = inspect_tiff_layers(surface / "x.tif")
            report = audit_tifxyz_integrity(surface)

        self.assertEqual(parsed["layer_count"], 1)
        self.assertEqual(parsed["visible_layers"], [1])
        self.assertEqual(parsed["hidden_layers"], [])
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["tiffs"]["x"]["layers"]["hidden_layers"], [])
        json.dumps(report, allow_nan=False)

        hidden_tag = _build_8bimlayr(
            [((0, 0, 3, 4), True, 4), ((0, 0, 3, 4), False, 2)],
            negative_count=True,
            pad_byte=True,
        )
        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), x_tag_37724=hidden_tag)
            report = audit_tifxyz_integrity(surface)

        self.assertEqual(report["status"], "warning")
        self.assertIn("tiff-hidden-layer", _codes(report))
        self.assertEqual(report["tiffs"]["x"]["layers"]["layer_count"], 2)
        self.assertEqual(report["tiffs"]["x"]["layers"]["visible_layers"], [1])
        self.assertEqual(report["tiffs"]["x"]["layers"]["hidden_layers"], [2])
        matching = [
            item for item in report["findings"] if item["code"] == "tiff-hidden-layer"
        ]
        self.assertEqual(matching[0]["file"], "x.tif")
        self.assertEqual(matching[0]["count"], 1)
        json.dumps(report, allow_nan=False)

    def test_malformed_and_non_layr_tag_37724_are_handled_safely(self) -> None:
        truncated = b"Adobe Photoshop Document Data Block\x008BIMLayr" + struct.pack(">Ih", 40, 1)
        with self.assertRaises(ValueError):
            parse_tiff_8bimlayr(truncated)

        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), x_tag_37724=truncated)
            invalid_report = audit_tifxyz_integrity(surface)
        self.assertEqual(invalid_report["status"], "warning")
        self.assertIn("tiff-layer-metadata-invalid", _codes(invalid_report))
        json.dumps(invalid_report, allow_nan=False)

        non_layr = b"Adobe Photoshop Document Data Block\x008BIMLMsk\x00\x00\x00\x00"
        with tempfile.TemporaryDirectory() as temp:
            surface = _make_surface(Path(temp), x_tag_37724=non_layr)
            info_report = audit_tifxyz_integrity(surface)
        self.assertEqual(info_report["status"], "pass")
        self.assertIn("tiff-image-source-data-unparsed", _codes(info_report))
        json.dumps(info_report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
