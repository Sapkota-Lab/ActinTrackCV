"""Tests for explicit video structural Run Metrics integration (VO-2C)."""

from __future__ import annotations

import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication

from actintrack_app.annotation_schema import build_sample_annotation
from actintrack_app.condition_group_manager import create_condition_group
from actintrack_app.gui import MainWindow
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.metadata import get_sample_annotation, save_sample_crop_annotation
from actintrack_app.metrics_compute import (
    compute_and_persist_video_structural_orientation,
    compute_video_metrics,
)
from actintrack_app.motion_index import MotionIndexParams
from actintrack_app.optical_flow_motion_index import OpticalFlowSettings
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure
from actintrack_app.sample_result_state import classify_metric_state
from actintrack_app.sample_service import create_sample_from_data
from actintrack_app.schema_compat import (
    draft_tracking_path,
    draft_video_structural_orientation_path,
)
from actintrack_app.scientific_annotations import (
    CellRegion,
    CutoffBoundary,
    NucleusReference,
    valid_mask_crop_local,
)
from actintrack_app.structural_orientation import StructuralOrientationSettings
from actintrack_app.timing_provenance import TimingMetadata
from actintrack_app.utils import CROP_METADATA_JSON, METADATA_DIR
from actintrack_app.preview_workflow import DECODE_STATUS_OPEN_FAILED
from actintrack_app.video_structural_orientation import (
    VideoStructuralOrientationResult,
)
from actintrack_app.video_structural_orientation_freshness import (
    FRESHNESS_CURRENT,
    FRESHNESS_STALE,
    evaluate_video_structural_snapshot_freshness,
)
from actintrack_app.video_structural_orientation_persistence import (
    VideoStructuralOrientationRunInputs,
    VideoStructuralOrientationSourceIdentity,
    load_video_structural_orientation_snapshot,
)
from actintrack_app.workflow_state import build_workflow_snapshot


def _cable_frame(angle_deg: float, shape: tuple[int, int] = (128, 128)) -> np.ndarray:
    rng = np.random.default_rng(909 + int(angle_deg * 10))
    frame = rng.normal(10.0, 3.0, shape).clip(0, 255).astype(np.uint8)
    height, width = shape
    center = np.array([width * 0.69, height * 0.50], dtype=np.float64)
    direction = np.array(
        [np.cos(np.deg2rad(angle_deg)), np.sin(np.deg2rad(angle_deg))]
    )
    p0 = tuple(np.round(center - direction * 25).astype(int))
    p1 = tuple(np.round(center + direction * 25).astype(int))
    cv2.line(frame, p0, p1, 220, 3, cv2.LINE_AA)
    gray = cv2.GaussianBlur(frame, (3, 3), 0)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _write_video(path: Path, frames: list[np.ndarray]) -> bool:
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        5.0,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        return False
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path.is_file() and path.stat().st_size > 0


class VideoStructuralRunMetricsGateTests(unittest.TestCase):
    def test_video_ready_without_timing_when_nucleus_is_confirmed(self) -> None:
        snap = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=True,
            has_cutoff=True,
            timing_confirmed=False,
            has_valid_video_timing=False,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.VIDEO,
        )
        self.assertTrue(snap.ready_to_run)
        self.assertIsNone(snap.run_metrics_block_reason())

    def test_video_pending_nucleus_without_timing_is_blocked(self) -> None:
        snap = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=True,
            has_cutoff=True,
            timing_confirmed=False,
            has_valid_video_timing=False,
            metrics_present=False,
            metrics_stale=False,
            nucleus_pending_review=True,
            media_type=SampleMediaType.VIDEO,
        )
        self.assertFalse(snap.ready_to_run)
        self.assertEqual(snap.run_metrics_block_reason(), "Nucleus is pending review")

    def test_video_motion_still_ready_without_nucleus(self) -> None:
        snap = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=False,
            has_cutoff=True,
            timing_confirmed=True,
            has_valid_video_timing=True,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.VIDEO,
        )
        self.assertTrue(snap.ready_to_run)

    def test_image_rules_are_unchanged(self) -> None:
        missing = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=False,
            has_cutoff=True,
            timing_confirmed=False,
            has_valid_video_timing=False,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.IMAGE,
        )
        self.assertFalse(missing.ready_to_run)
        ready = build_workflow_snapshot(
            has_sample=True,
            has_crop=True,
            has_cell_region=True,
            has_nucleus=True,
            has_cutoff=True,
            timing_confirmed=False,
            has_valid_video_timing=False,
            metrics_present=False,
            metrics_stale=False,
            media_type=SampleMediaType.IMAGE,
        )
        self.assertTrue(ready.ready_to_run)

    def test_preview_does_not_compute_video_structural_orientation(self) -> None:
        source = inspect.getsource(MainWindow)
        self.assertNotIn(
            "compute_video_structural_orientation",
            inspect.getsource(MainWindow._resolve_metric_preview_analysis_for_sample),
        )
        self.assertIn("compute_and_persist_video_structural_orientation", source)


class VideoStructuralRunMetricsComputeTests(unittest.TestCase):
    def test_persist_helper_writes_snapshot_without_motion(self) -> None:
        frames = [_cable_frame(angle) for angle in (0.0, 45.0, 90.0)]
        crop = RectROI(8, 8, 96, 96)
        nucleus = (20.0, 48.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.avi"
            if not _write_video(video, frames):
                self.skipTest("MJPG encoder is unavailable")
            mask = np.ones((96, 96), dtype=bool)
            inputs = VideoStructuralOrientationRunInputs(
                source_identity=VideoStructuralOrientationSourceIdentity(
                    path=str(video.resolve()),
                    filename=video.name,
                ),
                orientation=OrientationState(),
                effective_oriented_crop=crop,
                nucleus_xy_px=nucleus,
                cell_region=None,
                cutoff_boundary=None,
                valid_mask=mask,
                settings=StructuralOrientationSettings(),
            )
            result = compute_and_persist_video_structural_orientation(
                root=root,
                sample_id="sample_1",
                run_id="run-structural-1",
                run_inputs=inputs,
            )
            loaded = load_video_structural_orientation_snapshot(root, "sample_1")
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.run_id, "run-structural-1")
        self.assertEqual(loaded.result.sample_id, "sample_1")
        self.assertEqual(len(loaded.result.frame_outcomes), len(result.frame_outcomes))
        self.assertEqual(loaded.run_inputs.nucleus_xy_px, nucleus)
        self.assertEqual(loaded.run_inputs.effective_oriented_crop, crop)

    def test_compute_uses_run_inputs_not_duplicate_arguments(self) -> None:
        crop = RectROI(8, 8, 96, 96)
        inputs = VideoStructuralOrientationRunInputs(
            source_identity=VideoStructuralOrientationSourceIdentity(
                path="/tmp/clip.avi",
                filename="clip.avi",
            ),
            orientation=OrientationState(rotation_angle_degrees=90.0),
            effective_oriented_crop=crop,
            nucleus_xy_px=(20.0, 48.0),
            cell_region=None,
            cutoff_boundary=None,
            valid_mask=np.ones((96, 96), dtype=bool),
            settings=StructuralOrientationSettings(sample_spacing_px=4),
        )
        failed = VideoStructuralOrientationResult(
            sample_id="sample_1",
            frame_outcomes=(),
            reported_frame_count=None,
            decoded_frame_count=0,
            scientifically_valid_frame_count=0,
            terminal_decoding_status=DECODE_STATUS_OPEN_FAILED,
            terminal_decoding_reason="Cannot open data file",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch(
                "actintrack_app.metrics_compute.compute_video_structural_orientation_from_path",
                return_value=failed,
            ) as mocked:
                result = compute_and_persist_video_structural_orientation(
                    root=root,
                    sample_id="sample_1",
                    run_id="run-structural-1",
                    run_inputs=inputs,
                )
            mocked.assert_called_once_with(
                Path(inputs.source_identity.path),
                inputs.orientation,
                inputs.effective_oriented_crop,
                sample_id="sample_1",
                nucleus_xy_px=inputs.nucleus_xy_px,
                valid_mask=inputs.valid_mask,
                settings=inputs.settings,
            )
            self.assertEqual(result.terminal_decoding_status, DECODE_STATUS_OPEN_FAILED)
            self.assertIsNone(
                load_video_structural_orientation_snapshot(root, "sample_1")
            )

    def test_open_failed_rerun_preserves_last_good_snapshot(self) -> None:
        frames = [_cable_frame(angle) for angle in (0.0, 45.0, 90.0)]
        crop = RectROI(8, 8, 96, 96)
        nucleus = (20.0, 48.0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "clip.avi"
            if not _write_video(video, frames):
                self.skipTest("MJPG encoder is unavailable")
            mask = np.ones((96, 96), dtype=bool)
            inputs = VideoStructuralOrientationRunInputs(
                source_identity=VideoStructuralOrientationSourceIdentity(
                    path=str(video.resolve()),
                    filename=video.name,
                ),
                orientation=OrientationState(),
                effective_oriented_crop=crop,
                nucleus_xy_px=nucleus,
                cell_region=None,
                cutoff_boundary=None,
                valid_mask=mask,
                settings=StructuralOrientationSettings(),
            )
            compute_and_persist_video_structural_orientation(
                root=root,
                sample_id="sample_1",
                run_id="run-good",
                run_inputs=inputs,
            )
            video.write_bytes(b"not-a-video")
            failed = compute_and_persist_video_structural_orientation(
                root=root,
                sample_id="sample_1",
                run_id="run-failed",
                run_inputs=inputs,
            )
            loaded = load_video_structural_orientation_snapshot(root, "sample_1")
            freshness = evaluate_video_structural_snapshot_freshness(
                root, "sample_1", inputs
            )
        self.assertEqual(failed.terminal_decoding_status, DECODE_STATUS_OPEN_FAILED)
        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertEqual(loaded.run_id, "run-good")
        self.assertEqual(freshness.freshness, FRESHNESS_CURRENT)
        self.assertGreater(loaded.result.scientifically_valid_frame_count, 0)

    def test_motion_compute_still_requires_timing(self) -> None:
        timing = TimingMetadata(
            observed_video_fps=5.0,
            analysis_seconds_per_frame=0.2,
            timing_source="video_header",
            confirmed=True,
        )
        result = compute_video_metrics(
            path=Path("missing.avi"),
            orientation=OrientationState(),
            roi=RectROI(0, 0, 32, 32),
            params=MotionIndexParams(),
            of_settings=OpticalFlowSettings(),
            valid_mask=None,
            nucleus_xy_px=None,
            sample_id="sample_1",
            timing=timing,
        )
        self.assertEqual(result.status, "unavailable")
        self.assertIsNone(result.orientation)

    def test_structural_only_status_and_stale_classification(self) -> None:
        self.assertEqual(
            classify_metric_state(
                sample_id="S1",
                has_valid_data_and_roi=True,
                running=False,
                track=None,
                optical_flow=None,
                stale=False,
                error_flag=False,
                video_structural_present=True,
                video_structural_ok=True,
                video_structural_stale=False,
            ),
            "analyzed",
        )
        self.assertEqual(
            classify_metric_state(
                sample_id="S1",
                has_valid_data_and_roi=True,
                running=False,
                track=None,
                optical_flow=None,
                stale=False,
                error_flag=False,
                video_structural_present=True,
                video_structural_ok=True,
                video_structural_stale=True,
            ),
            "stale",
        )
        self.assertEqual(
            classify_metric_state(
                sample_id="S1",
                has_valid_data_and_roi=True,
                running=False,
                track=None,
                optical_flow=None,
                stale=False,
                error_flag=True,
                video_structural_present=True,
                video_structural_ok=False,
            ),
            "error",
        )


class VideoStructuralGuiRunMetricsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _workspace_with_video(self, *, with_nucleus: bool) -> tuple[Path, str, Path]:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(tmp, ignore_errors=True))
        root = tmp / "ws"
        create_project_structure(root)
        breed = create_condition_group(root, "WT").id
        source = tmp / "clip.avi"
        frames = [_cable_frame(angle) for angle in (15.0, 45.0, 75.0)]
        if not _write_video(source, frames):
            self.skipTest("MJPG encoder is unavailable")
        _batch, row = create_sample_from_data(root, breed, source)
        sample_id = str(row["sample_id"])
        crop = RectROI(8, 8, 112, 112)
        region = CellRegion.from_rect(crop)
        cutoff = CutoffBoundary(y=110.0)
        nucleus = NucleusReference(x=28.0, y=110.0) if with_nucleus else None
        stored = root / str(row["stored_path"])
        ann = build_sample_annotation(
            sample_id=sample_id,
            group=breed,
            batch_name=str(row.get("batch_name", "clip")),
            batch_id=str(row.get("batch_id", "")),
            original_file=str(row.get("original_filename", source.name)),
            stored_raw_path=str(row.get("stored_path", "")),
            reference_frame_index=0,
            orientation=OrientationState(),
            roi=crop,
            original_dimensions={"width": 128, "height": 128},
            oriented_dimensions={"width": 128, "height": 128},
            review_status="approved",
            nucleus_reference=nucleus,
            cutoff_boundary=cutoff,
            cell_region=region,
        )
        save_sample_crop_annotation(root / METADATA_DIR / CROP_METADATA_JSON, sample_id, ann)
        return root, sample_id, stored

    def _open(self, root: Path) -> MainWindow:
        with patch(
            "actintrack_app.gui.default_workspace_root", return_value=root
        ), patch("actintrack_app.gui.DEFAULT_SOURCE_ROOT", root):
            window = MainWindow()
        window._project_root = root
        return window

    def test_explicit_run_persists_structural_snapshot_and_batch_route(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "analyzed")
            snapshot = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertTrue(snapshot.run_id)
            self.assertEqual(snapshot.result.sample_id, sample_id)
            first_run_id = snapshot.run_id
            window.run_metrics_for_sample_ids([sample_id])
            again = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(again)
            assert again is not None
            self.assertNotEqual(again.run_id, first_run_id)
            self.assertEqual(window._metric_state_for_sample(sample_id), "analyzed")
        finally:
            window.close()

    def test_motion_without_nucleus_does_not_write_structural_snapshot(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=False)
        window = self._open(root)
        window._current_sample_id = None
        try:
            window.run_metrics_for_sample_id(sample_id)
            self.assertIsNone(
                load_video_structural_orientation_snapshot(root, sample_id)
            )
        finally:
            window.close()

    def test_structural_runs_when_timing_unavailable(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "analyzed")
            self.assertIsNotNone(
                load_video_structural_orientation_snapshot(root, sample_id)
            )
            self.assertFalse(draft_tracking_path(root, sample_id).is_file())
            self.assertEqual(window._metric_state_for_sample(sample_id), "analyzed")
        finally:
            window.close()

    def test_motion_invalidation_keeps_video_snapshot_and_stale_after_crop_change(
        self,
    ) -> None:
        root, sample_id, stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            window.run_metrics_for_sample_id(sample_id)
            path = draft_video_structural_orientation_path(root, sample_id)
            self.assertTrue(path.is_file())
            window._invalidate_tracking_result_for_sample(sample_id)
            self.assertTrue(path.is_file())
            crop = RectROI(10, 8, 112, 112)
            inputs = VideoStructuralOrientationRunInputs(
                source_identity=VideoStructuralOrientationSourceIdentity(
                    path=str(stored.resolve()),
                    filename=stored.name,
                ),
                orientation=OrientationState(),
                effective_oriented_crop=crop,
                nucleus_xy_px=(18.0, 102.0),
                cell_region=CellRegion.from_rect(crop),
                cutoff_boundary=CutoffBoundary(y=110.0),
                valid_mask=valid_mask_crop_local(
                    crop,
                    cell_region=CellRegion.from_rect(crop),
                    cutoff=CutoffBoundary(y=110.0),
                ),
                settings=StructuralOrientationSettings(),
            )
            freshness = evaluate_video_structural_snapshot_freshness(
                root, sample_id, inputs
            )
            self.assertEqual(freshness.freshness, FRESHNESS_STALE)
            self.assertEqual(window._metric_state_for_sample(sample_id), "analyzed")
            ann = dict(get_sample_annotation(root, sample_id) or {})
            changed = build_sample_annotation(
                sample_id=sample_id,
                group=str(ann.get("group", "")),
                batch_name=str(ann.get("batch_name", "")),
                batch_id=str(ann.get("batch_id", "")),
                original_file=str(ann.get("original_file", "")),
                stored_raw_path=str(ann.get("stored_raw_path", "")),
                reference_frame_index=0,
                orientation=OrientationState(),
                roi=crop,
                original_dimensions={"width": 128, "height": 128},
                oriented_dimensions={"width": 128, "height": 128},
                review_status="approved",
                nucleus_reference=NucleusReference(x=28.0, y=110.0),
                cutoff_boundary=CutoffBoundary(y=110.0),
                cell_region=CellRegion.from_rect(crop),
            )
            save_sample_crop_annotation(
                root / METADATA_DIR / CROP_METADATA_JSON, sample_id, changed
            )
            self.assertEqual(window._metric_state_for_sample(sample_id), "stale")
        finally:
            window.close()

    def test_opening_workspace_does_not_compute_structural_orientation(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        try:
            self.assertIsNone(
                load_video_structural_orientation_snapshot(root, sample_id)
            )
            self.assertFalse(draft_tracking_path(root, sample_id).is_file())
        finally:
            window.close()

    def test_motion_exception_does_not_skip_structural_orientation(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            with patch(
                "actintrack_app.gui.dispatch_metrics_compute",
                side_effect=OSError("test failure"),
            ):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "error")
            snapshot = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(snapshot)
            assert snapshot is not None
            self.assertGreater(snapshot.result.scientifically_valid_frame_count, 0)
            self.assertFalse(draft_tracking_path(root, sample_id).is_file())
            errors = window._metric_method_errors_by_sample.get(sample_id) or {}
            self.assertIn("test failure", errors.get("motion", ""))
            self.assertNotIn("structural", errors)
        finally:
            window.close()

    def test_motion_save_failure_does_not_skip_structural_orientation(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            with patch.object(
                window,
                "_commit_tracking_result_for_sid",
                side_effect=OSError("motion save failure"),
            ):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "error")
            self.assertIsNotNone(
                load_video_structural_orientation_snapshot(root, sample_id)
            )
            errors = window._metric_method_errors_by_sample.get(sample_id) or {}
            self.assertIn("motion save failure", errors.get("motion", ""))
        finally:
            window.close()

    def test_structural_exception_does_not_skip_motion(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            with patch(
                "actintrack_app.gui.compute_and_persist_video_structural_orientation",
                side_effect=OSError("orientation failure"),
            ):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "error")
            self.assertTrue(draft_tracking_path(root, sample_id).is_file())
            self.assertIsNone(
                load_video_structural_orientation_snapshot(root, sample_id)
            )
            errors = window._metric_method_errors_by_sample.get(sample_id) or {}
            self.assertIn("orientation failure", errors.get("structural", ""))
            self.assertNotIn("motion", errors)
        finally:
            window.close()

    def test_motion_failure_rerun_keeps_prior_motion_and_refreshes_structural(
        self,
    ) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
            first = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(first)
            assert first is not None
            tracking_before = draft_tracking_path(root, sample_id).read_text(
                encoding="utf-8"
            )
            with patch(
                "actintrack_app.gui.dispatch_metrics_compute",
                side_effect=OSError("test failure"),
            ):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "error")
            self.assertEqual(
                draft_tracking_path(root, sample_id).read_text(encoding="utf-8"),
                tracking_before,
            )
            again = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(again)
            assert again is not None
            self.assertNotEqual(again.run_id, first.run_id)
            errors = window._metric_method_errors_by_sample.get(sample_id) or {}
            self.assertIn("test failure", errors.get("motion", ""))
        finally:
            window.close()

    def test_structural_failure_rerun_keeps_prior_snapshot_and_refreshes_motion(
        self,
    ) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            self.assertEqual(window.run_metrics_for_sample_id(sample_id), "analyzed")
            first = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(first)
            assert first is not None
            with patch(
                "actintrack_app.gui.compute_and_persist_video_structural_orientation",
                side_effect=OSError("orientation failure"),
            ):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "error")
            kept = load_video_structural_orientation_snapshot(root, sample_id)
            self.assertIsNotNone(kept)
            assert kept is not None
            self.assertEqual(kept.run_id, first.run_id)
            self.assertTrue(draft_tracking_path(root, sample_id).is_file())
            errors = window._metric_method_errors_by_sample.get(sample_id) or {}
            self.assertIn("orientation failure", errors.get("structural", ""))
        finally:
            window.close()

    def test_failed_structural_save_does_not_report_silent_success(self) -> None:
        root, sample_id, _stored = self._workspace_with_video(with_nucleus=True)
        window = self._open(root)
        window._current_sample_id = None
        try:
            with patch.object(window, "_timing_from_sample_video", return_value=None), patch(
                "actintrack_app.gui.compute_and_persist_video_structural_orientation",
                side_effect=OSError("persist failed"),
            ):
                status = window.run_metrics_for_sample_id(sample_id)
            self.assertEqual(status, "error")
            self.assertIsNone(
                load_video_structural_orientation_snapshot(root, sample_id)
            )
            self.assertEqual(window._metric_state_for_sample(sample_id), "error")
        finally:
            window.close()


if __name__ == "__main__":
    unittest.main()
