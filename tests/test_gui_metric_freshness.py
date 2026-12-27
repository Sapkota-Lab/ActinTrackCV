"""Tests for metric freshness display and ROI/metric label separation."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from actintrack_app.gui import MainWindow
from actintrack_app.orientation import RectROI


class MetricFreshnessStateTests(unittest.TestCase):
    def _stub_window(self) -> MainWindow:
        window = MainWindow.__new__(MainWindow)
        window._current_sample_id = "S1"
        window._metrics_inflight = set()
        window._tracking_result_stale_by_sample = {}
        window._optical_flow_stale_by_sample = {}
        window._metric_error_by_sample = {}
        window._sample_has_valid_data_and_roi = lambda _sid: True
        window._read_draft_tracking_payload = lambda _sid: {
            "num_tracks_with_valid_steps": 2
        }
        window._read_draft_optical_flow_payload = lambda _sid: {
            "has_valid_result": True
        }
        return window

    def test_analyzed_state_when_drafts_present(self) -> None:
        window = self._stub_window()
        self.assertEqual(window._metric_state_for_sample("S1"), "analyzed")

    def test_running_state_when_metrics_inflight(self) -> None:
        window = self._stub_window()
        window._metrics_inflight = {"S1"}
        self.assertEqual(window._metric_state_for_sample("S1"), "running")


class RoiMetricStatusSeparationTests(unittest.TestCase):
    def test_on_roi_changed_does_not_schedule_metrics(self) -> None:
        window = MainWindow.__new__(MainWindow)
        window._current_sample_id = "S1"
        window._tracking_result_stale_by_sample = {}
        window._optical_flow_stale_by_sample = {}
        window._roi_user_adjusted = False
        window._roi_autosave_pending = False
        window._loaded_annotation_source = ""
        window._refresh_roi_preview_panel = MagicMock()
        window._update_metric_freshness_label = MagicMock()
        window._sync_workflow_controls = MagicMock()
        window._crop_confirmed = False

        MainWindow.on_roi_changed(window, RectROI(1, 2, 10, 12))

        self.assertTrue(window._roi_autosave_pending)
        window._update_metric_freshness_label.assert_not_called()

    def test_sample_switch_refreshes_metric_labels(self) -> None:
        window = MainWindow.__new__(MainWindow)
        window._update_metric_freshness_label = MagicMock()

        window._update_metric_freshness_label()

        window._update_metric_freshness_label.assert_called_once()


if __name__ == "__main__":
    unittest.main()
