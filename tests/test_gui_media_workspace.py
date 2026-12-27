"""Media-specific Metric Analysis controls and playback visibility."""

from __future__ import annotations

import inspect
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt6.QtWidgets import QApplication

from actintrack_app.gui import MainWindow
from actintrack_app.media_capabilities import SampleMediaType
from actintrack_app.metrics_compute import dispatch_metrics_compute
from actintrack_app.orientation import OrientationState, RectROI
from actintrack_app.project_manager import create_project_structure


class MediaWorkspaceVisibilityTests(unittest.TestCase):
    def _window(self, media: SampleMediaType, *, metric_view: bool) -> MainWindow:
        window = MainWindow.__new__(MainWindow)
        window._current_sample_id = "S1"
        window._base_frame = object()
        window._metric_analysis_view_active = metric_view
        window._preview_mode = "cropped_tracking" if metric_view else "full"
        window._total_frames = 1 if media is SampleMediaType.IMAGE else 8
        window._cropped_preview = MagicMock(frames=[object()] * window._total_frames)
        window._preview_playing = False
        window._cropped_metric_mode = (
            "orientation" if media is SampleMediaType.IMAGE else "template"
        )
        window._sample_media_type_for_id = lambda _sid: media
        window._metric_settings_stack = MagicMock()
        window._metric_settings_spacer = MagicMock()
        window._sample_playback_host = MagicMock()
        window._bottom_chrome_spacer = MagicMock()
        window.btn_playback_toggle = MagicMock()
        window.slider_sample_frame = MagicMock()
        window._sample_playback_widgets = (
            window.btn_playback_toggle,
            window.slider_sample_frame,
        )
        window._adjacent_panel_stack = MagicMock()
        window._right_stack = MagicMock()
        return window

    def test_image_hides_tracking_settings_and_playback_in_metric_analysis(self) -> None:
        window = self._window(SampleMediaType.IMAGE, metric_view=True)

        MainWindow._show_cropped_metric_settings_view(window)
        MainWindow._update_playback_controls_state(window)

        window._metric_settings_stack.setVisible.assert_called_with(False)
        window._metric_settings_spacer.setVisible.assert_called_with(True)
        window._sample_playback_host.setVisible.assert_called_with(False)
        window._bottom_chrome_spacer.setVisible.assert_called_with(True)
        window._right_stack.setCurrentIndex.assert_called_with(2)

    def test_video_keeps_tracking_settings_and_playback_in_metric_analysis(self) -> None:
        window = self._window(SampleMediaType.VIDEO, metric_view=True)

        MainWindow._show_cropped_metric_settings_view(window)
        MainWindow._update_playback_controls_state(window)

        window._metric_settings_stack.setVisible.assert_called_with(True)
        window._metric_settings_spacer.setVisible.assert_called_with(False)
        window._sample_playback_host.setVisible.assert_called_with(True)
        window._right_stack.setCurrentIndex.assert_called_with(0)

    def test_image_hides_playback_in_full_preview(self) -> None:
        window = self._window(SampleMediaType.IMAGE, metric_view=False)

        MainWindow._update_playback_controls_state(window)

        window._sample_playback_host.setVisible.assert_called_with(False)

    def test_video_shows_playback_in_full_preview(self) -> None:
        window = self._window(SampleMediaType.VIDEO, metric_view=False)

        MainWindow._update_playback_controls_state(window)

        window._sample_playback_host.setVisible.assert_called_with(True)

    def test_switching_media_restores_video_controls(self) -> None:
        window = self._window(SampleMediaType.IMAGE, metric_view=False)
        MainWindow._update_playback_controls_state(window)
        window._sample_playback_host.setVisible.assert_called_with(False)

        window._sample_media_type_for_id = lambda _sid: SampleMediaType.VIDEO
        window._cropped_metric_mode = "template"
        window._total_frames = 8
        MainWindow._update_playback_controls_state(window)
        window._sample_playback_host.setVisible.assert_called_with(True)
        MainWindow._sync_metric_settings_for_media(window)
        window._metric_settings_stack.setVisible.assert_called_with(True)
        window._metric_settings_spacer.setVisible.assert_called_with(False)


class ImageDispatchTests(unittest.TestCase):
    def test_image_dispatch_does_not_call_video_pipelines(self) -> None:
        with patch(
            "actintrack_app.metrics_compute.compute_video_metrics"
        ) as video, patch(
            "actintrack_app.metrics_compute.compute_optical_flow_motion_index"
        ) as optical_flow, patch(
            "actintrack_app.metrics_compute.compute_image_orientation_metrics",
            return_value=MagicMock(tracking=None, optical_flow=None),
        ) as orientation:
            dispatch_metrics_compute(
                media_type=SampleMediaType.IMAGE,
                path=__import__("pathlib").Path("cell.jpg"),
                orientation=OrientationState(),
                roi=RectROI(0, 0, 8, 8),
                params=MagicMock(),
                of_settings=MagicMock(),
                valid_mask=None,
                nucleus_xy_px=(2.0, 2.0),
                sample_id="S1",
            )

        orientation.assert_called_once()
        video.assert_not_called()
        optical_flow.assert_not_called()

    def test_image_run_metrics_does_not_read_temporal_settings(self) -> None:
        source = inspect.getsource(MainWindow._compute_metrics_for_sample)
        image_branch = source.split("IMAGE: orientation only", 1)[1].split(
            "self._metrics_inflight.add", 1
        )[0]
        self.assertNotIn("_tracking_params_for_sample", image_branch)
        self.assertNotIn("_optical_flow_settings_for_sample", image_branch)
        self.assertIn("dispatch_metrics_compute", source)


class LiveMediaWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _open(self, root: Path) -> MainWindow:
        create_project_structure(root)
        with patch(
            "actintrack_app.gui.default_workspace_root", return_value=root
        ), patch("actintrack_app.gui.DEFAULT_SOURCE_ROOT", root):
            return MainWindow()

    def _bind_sample(
        self,
        window: MainWindow,
        *,
        media: SampleMediaType,
        frames: int,
        metric_view: bool,
    ) -> None:
        sample_id = "IMG1" if media is SampleMediaType.IMAGE else "VID1"
        window._current_sample = {
            "sample_id": sample_id,
            "media_type": media.value,
            "stored_path": "raw/cell.jpg" if media is SampleMediaType.IMAGE else "raw/cell.mp4",
        }
        window._current_sample_id = sample_id
        window._base_frame = np.zeros((32, 32, 3), dtype=np.uint8)
        window._total_frames = frames
        window._preview_frame_index = 0
        window._frame_index = 0
        window._preview_playing = False
        window._metric_analysis_view_active = metric_view
        window._preview_mode = "cropped_tracking" if metric_view else "full"
        window._cropped_metric_mode = (
            "orientation" if media is SampleMediaType.IMAGE else "template"
        )
        window._cropped_preview = MagicMock(frames=[object()] * frames)
        if metric_view:
            window._ensure_metric_view_shell_visible()
        else:
            window._metric_analysis_view_active = False
            window._preview_mode = "full"
            window._show_roi_controls_view()
        window._sync_workflow_controls()
        window._update_playback_controls_state()
        self.app.processEvents()

    def _assert_playback_hidden(self, window: MainWindow) -> None:
        self.assertFalse(window._sample_playback_host.isVisible())
        for widget in window._sample_playback_widgets:
            self.assertFalse(widget.isVisible())

    def _assert_playback_shown(self, window: MainWindow) -> None:
        self.assertTrue(window._sample_playback_host.isVisible())
        self.assertTrue(window.btn_playback_toggle.isVisible())
        self.assertTrue(window.slider_sample_frame.isVisible())
        self.assertTrue(window.chk_playback_loop.isVisible())

    def test_live_image_and_video_workspace_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            window = self._open(Path(tmp) / "ws")
            try:
                window.resize(1280, 720)
                window.show()
                self.app.processEvents()

                self.assertFalse(hasattr(window, "btn_show_orientation_angles"))

                self._bind_sample(
                    window,
                    media=SampleMediaType.IMAGE,
                    frames=1,
                    metric_view=False,
                )
                self._assert_playback_hidden(window)

                self._bind_sample(
                    window,
                    media=SampleMediaType.IMAGE,
                    frames=1,
                    metric_view=True,
                )
                self.assertEqual(window._adjacent_panel_stack.currentIndex(), 1)
                self.assertTrue(window.combo_metric_mode.isVisible())
                self.assertEqual(window.combo_metric_mode.currentData(), "orientation")
                self.assertFalse(window._metric_settings_stack.isVisible())
                self.assertFalse(window.spin_track_points.isVisible())
                self.assertFalse(window.spin_track_lookahead.isVisible())
                combo_top = window.combo_metric_mode.mapTo(
                    window._metric_settings_host,
                    window.combo_metric_mode.rect().topLeft(),
                ).y()
                self.assertLess(combo_top, 80)
                self._assert_playback_hidden(window)

                self._bind_sample(
                    window,
                    media=SampleMediaType.VIDEO,
                    frames=8,
                    metric_view=True,
                )
                self.assertTrue(window._metric_settings_stack.isVisible())
                self.assertTrue(window.spin_track_points.isVisible())
                self.assertTrue(window.combo_track_method.isVisible())
                self._assert_playback_shown(window)

                self._bind_sample(
                    window,
                    media=SampleMediaType.VIDEO,
                    frames=8,
                    metric_view=False,
                )
                self._assert_playback_shown(window)

                self._bind_sample(
                    window,
                    media=SampleMediaType.IMAGE,
                    frames=1,
                    metric_view=True,
                )
                self.assertFalse(window._metric_settings_stack.isVisible())
                self._assert_playback_hidden(window)

                window._exit_cropped_preview_mode()
                self.app.processEvents()
                self._assert_playback_hidden(window)
            finally:
                window.close()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
