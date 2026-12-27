"""Analysis workspace tabs, grouped headers, and view-state preservation."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QHeaderView, QPushButton

from actintrack_app.analysis_header import (
    GroupedAnalysisHeader,
    measurement_header_groups,
)
from actintrack_app.analysis_service import (
    AnalysisReport,
    BreedComparisonRow,
    BreedSummaryRow,
    SampleAnalysisRow,
    SampleMetrics,
)
from actintrack_app.analysis_view import (
    ALL_CONDITION_GROUPS_LABEL,
    ANALYSIS_TAB_COMPARISON,
    ANALYSIS_TAB_CONDITION_GROUPS,
    ANALYSIS_TAB_SAMPLE_DETAILS,
    SAMPLE_NAME_MAX_WIDTH,
    AnalysisViewWidget,
)
from actintrack_app.gui_styles import (
    ANALYSIS_TABLE_OBJECT_NAME,
    ANALYSIS_TAB_BAR_OBJECT_NAME,
    STYLE_ANALYSIS_TABLE,
    apply_application_design_system,
)


def _qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    apply_application_design_system(app)
    return app


def _sample(
    *,
    breed: str,
    label: str,
    group_id: str,
    sample_id: str,
    movement: float,
) -> SampleAnalysisRow:
    return SampleAnalysisRow(
        breed=breed,
        sample_label=label,
        batch_name=label,
        status="Draft tracking result",
        data_status="motion_index_generated",
        metrics=SampleMetrics(
            general_movement=movement,
            general_movement_px_per_frame=movement * 10,
            of_general_movement=movement / 2,
            of_general_movement_px_per_frame=movement * 5,
            toward_nucleus_velocity=0.05,
            toward_nucleus_px_per_frame=0.4,
            orientation_median_deg=41.25,
            has_valid_result=True,
            of_has_valid_result=True,
            orientation_has_valid_result=True,
        ),
        sample_ids=(sample_id,),
        condition_group_id=group_id,
    )


def _report() -> AnalysisReport:
    control = _sample(
        breed="Control",
        label="very_long_control_filename_for_analysis.mp4",
        group_id="cg_control",
        sample_id="S1",
        movement=0.12,
    )
    mutant = _sample(
        breed="Mutant",
        label="mutant_clip.mp4",
        group_id="cg_mutant",
        sample_id="S2",
        movement=0.30,
    )
    return AnalysisReport(
        breed_summaries=[
            BreedSummaryRow(
                breed="Control",
                sample_count=1,
                samples_with_results=1,
                avg_general_movement=0.12,
                avg_general_movement_px_per_frame=1.2,
                samples_with_general_movement_px_results=1,
                avg_of_general_movement=0.06,
                avg_of_general_movement_px_per_frame=0.6,
                samples_with_of_px_results=1,
                samples_with_of_results=1,
                condition_group_id="cg_control",
            ),
            BreedSummaryRow(
                breed="Mutant",
                sample_count=1,
                samples_with_results=1,
                avg_general_movement=0.30,
                avg_general_movement_px_per_frame=3.0,
                samples_with_general_movement_px_results=1,
                avg_of_general_movement=0.15,
                avg_of_general_movement_px_per_frame=1.5,
                samples_with_of_px_results=1,
                samples_with_of_results=1,
                condition_group_id="cg_mutant",
            ),
        ],
        sample_details=[control, mutant],
        breed_comparisons=[
            BreedComparisonRow(
                rank=1,
                breed="Mutant",
                avg_general_movement=0.30,
                avg_general_movement_px_per_frame=3.0,
                avg_of_general_movement=0.15,
                avg_of_general_movement_px_per_frame=1.5,
                valid_sample_count=1,
                condition_group_id="cg_mutant",
            ),
            BreedComparisonRow(
                rank=2,
                breed="Control",
                avg_general_movement=0.12,
                avg_general_movement_px_per_frame=1.2,
                avg_of_general_movement=0.06,
                avg_of_general_movement_px_per_frame=0.6,
                valid_sample_count=1,
                condition_group_id="cg_control",
            ),
        ],
    )


class AnalysisWorkspaceRedesignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = _qapp()

    def setUp(self) -> None:
        self.widget = AnalysisViewWidget()
        self.widget.resize(1100, 720)
        self.widget.show()
        self.widget.refresh(_report())
        self.app.processEvents()

    def tearDown(self) -> None:
        self.widget.close()
        self.app.processEvents()

    def test_default_tab_is_condition_groups(self) -> None:
        self.assertEqual(self.widget.current_analysis_tab(), 0)
        self.assertEqual(self.widget._tab_bar.tabText(0), ANALYSIS_TAB_CONDITION_GROUPS)
        self.assertEqual(self.widget._tab_bar.tabText(1), ANALYSIS_TAB_SAMPLE_DETAILS)
        self.assertEqual(self.widget._tab_bar.tabText(2), ANALYSIS_TAB_COMPARISON)
        self.assertEqual(self.widget._view_stack.currentIndex(), 0)
        self.assertTrue(self.widget.tbl_breed_summary.isVisible())
        self.assertFalse(self.widget.tbl_sample_details.isVisible())
        self.assertFalse(self.widget.tbl_comparison.isVisible())

    def test_tab_switch_does_not_rebuild_or_recompute(self) -> None:
        self.widget.set_analysis_tab(1)
        self.app.processEvents()
        self.assertTrue(self.widget.tbl_sample_details.isVisible())
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 2)
        self.widget.set_analysis_tab(2)
        self.app.processEvents()
        self.assertTrue(self.widget.tbl_comparison.isVisible())
        self.assertEqual(self.widget.tbl_comparison.item(0, 0).text(), "1")
        self.assertEqual(self.widget.tbl_comparison.item(0, 1).text(), "Mutant")

    def test_refresh_preserves_active_tab_and_filter(self) -> None:
        self.widget.set_analysis_tab(1)
        self.widget.apply_sample_group_filter("cg_mutant")
        self.widget.refresh(_report())
        self.assertEqual(self.widget.current_analysis_tab(), 1)
        self.assertEqual(self.widget._sample_group_filter_id, "cg_mutant")
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 1)
        self.assertEqual(self.widget.tbl_breed_summary.rowCount(), 2)
        self.assertEqual(self.widget.tbl_comparison.rowCount(), 2)

    def test_filter_state_survives_tab_switches(self) -> None:
        self.widget.set_analysis_tab(1)
        self.widget.apply_sample_group_filter("cg_control")
        self.widget.set_analysis_tab(0)
        self.widget.set_analysis_tab(2)
        self.widget.set_analysis_tab(1)
        self.assertEqual(self.widget._sample_group_filter_id, "cg_control")
        checked = [
            action.text()
            for action in self.widget.build_sample_group_header_menu().actions()
            if action.isChecked()
        ]
        self.assertEqual(checked, ["Control"])
        self.assertEqual(self.widget.tbl_sample_details.rowCount(), 1)
        self.assertEqual(self.widget.tbl_breed_summary.rowCount(), 2)

    def test_independent_sort_and_column_width_survive_tab_switch(self) -> None:
        summary = self.widget.tbl_breed_summary
        details = self.widget.tbl_sample_details
        summary.sortItems(0, Qt.SortOrder.DescendingOrder)
        summary.setColumnWidth(0, 180)
        self.widget.set_analysis_tab(1)
        self.app.processEvents()
        details.sortItems(1, Qt.SortOrder.DescendingOrder)
        details.setColumnWidth(1, 140)
        self.widget.set_analysis_tab(2)
        self.widget.set_analysis_tab(0)
        self.app.processEvents()
        self.assertEqual(summary.item(0, 0).text(), "Mutant")
        self.assertEqual(summary.columnWidth(0), 180)
        self.widget.set_analysis_tab(1)
        self.app.processEvents()
        self.assertEqual(
            details.item(0, 1).text(),
            "very_long_control_filename_for_analysis.mp4",
        )
        self.assertEqual(details.columnWidth(1), 140)

    def test_grouped_headers_cover_measurement_columns(self) -> None:
        expected = {
            self.widget.tbl_breed_summary: measurement_header_groups(
                ("Condition Group", "Samples")
            ),
            self.widget.tbl_sample_details: measurement_header_groups(
                ("Condition Group", "Sample", "Status")
            ),
            self.widget.tbl_comparison: measurement_header_groups(
                ("Rank", "Condition Group")
            ),
        }
        for table, groups in expected.items():
            header = table.horizontalHeader()
            self.assertIsInstance(header, GroupedAnalysisHeader)
            self.assertEqual(header.groups(), groups)
            covered = sum(group.span for group in groups)
            self.assertEqual(covered, table.columnCount())
            self.assertEqual(
                header.sectionResizeMode(0),
                QHeaderView.ResizeMode.Interactive,
            )
            self.assertFalse(header.stretchLastSection())

    def test_long_sample_names_are_capped_and_tooltipped(self) -> None:
        table = self.widget.tbl_sample_details
        row = 0
        for index in range(table.rowCount()):
            if "very_long_control" in table.item(index, 1).text():
                row = index
                break
        item = table.item(row, 1)
        self.assertLessEqual(table.columnWidth(1), SAMPLE_NAME_MAX_WIDTH)
        self.assertIn("very_long_control_filename_for_analysis.mp4", item.toolTip())
        self.assertEqual(table.textElideMode(), Qt.TextElideMode.ElideRight)

    def test_historical_toggle_does_not_change_primary_columns(self) -> None:
        before = (
            self.widget.tbl_breed_summary.columnCount(),
            self.widget.tbl_sample_details.columnCount(),
            self.widget.tbl_comparison.columnCount(),
        )
        self.assertTrue(self.widget.historical_host.isHidden())
        self.widget.chk_show_historical.setChecked(True)
        self.app.processEvents()
        self.assertFalse(self.widget.historical_host.isHidden())
        after = (
            self.widget.tbl_breed_summary.columnCount(),
            self.widget.tbl_sample_details.columnCount(),
            self.widget.tbl_comparison.columnCount(),
        )
        self.assertEqual(before, after)
        self.widget.chk_show_historical.setChecked(False)
        self.assertTrue(self.widget.historical_host.isHidden())

    def test_toolbar_places_return_left_and_refresh_right(self) -> None:
        refresh = QPushButton("Refresh Analysis")
        back = QPushButton("Return to Samples")
        self.widget.attach_navigation_buttons(refresh, back)
        self.app.processEvents()
        self.assertLess(back.x(), refresh.x())
        self.assertEqual(self.widget._tab_bar.objectName(), ANALYSIS_TAB_BAR_OBJECT_NAME)
        self.assertEqual(
            self.widget.tbl_breed_summary.objectName(), ANALYSIS_TABLE_OBJECT_NAME
        )
        self.assertIn("QScrollBar:horizontal", STYLE_ANALYSIS_TABLE)
        self.assertIn("add-line:horizontal", STYLE_ANALYSIS_TABLE)

    def test_empty_report_keeps_tabs_and_headers(self) -> None:
        self.widget.refresh(
            AnalysisReport([], [], [], "Open or create a workspace first.")
        )
        self.assertTrue(self.widget.lbl_empty.isVisible())
        self.assertEqual(self.widget.tbl_breed_summary.rowCount(), 0)
        self.assertEqual(self.widget.current_analysis_tab(), 0)
        self.assertFalse(hasattr(self.widget, "combo_sample_group_filter"))
        labels = [
            action.text()
            for action in self.widget.build_sample_group_header_menu().actions()
        ]
        self.assertEqual(labels, [ALL_CONDITION_GROUPS_LABEL])

    def test_refresh_from_each_tab_preserves_active_tab(self) -> None:
        for index in (0, 1, 2):
            self.widget.set_analysis_tab(index)
            self.widget.refresh(_report())
            self.app.processEvents()
            self.assertEqual(self.widget.current_analysis_tab(), index)
            self.assertEqual(self.widget._view_stack.currentIndex(), index)
            self.assertEqual(self.widget.tbl_breed_summary.rowCount(), 2)
            self.assertEqual(self.widget.tbl_sample_details.rowCount(), 2)
            self.assertEqual(self.widget.tbl_comparison.rowCount(), 2)

    def test_grouped_header_geometry_follows_column_resize(self) -> None:
        table = self.widget.tbl_breed_summary
        header = table.horizontalHeader()
        table.setColumnWidth(3, 140)
        self.app.processEvents()
        group = header.groups()[2]
        left = header.sectionViewportPosition(group.start)
        right = (
            header.sectionViewportPosition(group.start + group.span - 1)
            + header.sectionSize(group.start + group.span - 1)
        )
        self.assertEqual(group.title, "General Movement")
        self.assertEqual(right - left, sum(header.sectionSize(c) for c in group.columns))
        self.assertEqual(header.sectionSize(3), 140)

    def test_sort_indicator_targets_measurement_subcolumn(self) -> None:
        table = self.widget.tbl_breed_summary
        table.sortItems(3, Qt.SortOrder.DescendingOrder)
        header = table.horizontalHeader()
        self.assertEqual(header.sortIndicatorSection(), 3)
        self.assertEqual(header.sortIndicatorOrder(), Qt.SortOrder.DescendingOrder)
        self.assertEqual(table.item(0, 0).text(), "Mutant")

    def test_narrow_window_keeps_horizontal_scroll(self) -> None:
        self.widget.resize(640, 480)
        self.widget.set_analysis_tab(1)
        self.app.processEvents()
        table = self.widget.tbl_sample_details
        content = sum(table.columnWidth(i) for i in range(table.columnCount()))
        self.assertGreater(content, table.viewport().width())
        self.assertGreater(table.horizontalScrollBar().maximum(), 0)

    def test_large_sample_count_keeps_vertical_scroll(self) -> None:
        samples = [
            _sample(
                breed="Control",
                label=f"sample_{index:03d}.mp4",
                group_id="cg_control",
                sample_id=f"S{index}",
                movement=0.10 + index * 0.001,
            )
            for index in range(40)
        ]
        base = _report()
        report = AnalysisReport(
            base.breed_summaries,
            samples,
            base.breed_comparisons,
        )
        self.widget.resize(900, 420)
        self.widget.set_analysis_tab(1)
        self.widget.refresh(report)
        self.app.processEvents()
        table = self.widget.tbl_sample_details
        self.assertEqual(table.rowCount(), 40)
        self.assertGreater(table.verticalScrollBar().maximum(), 0)
        self.assertEqual(self.widget.tbl_breed_summary.rowCount(), 2)

    def test_sample_details_has_no_condition_group_dropdown(self) -> None:
        self.assertFalse(hasattr(self.widget, "combo_sample_group_filter"))
        self.widget.set_analysis_tab(1)
        self.app.processEvents()
        self.assertTrue(self.widget.tbl_sample_details.isVisible())

    def test_analysis_tables_share_upper_edge(self) -> None:
        tops = []
        for index, table in (
            (0, self.widget.tbl_breed_summary),
            (1, self.widget.tbl_sample_details),
            (2, self.widget.tbl_comparison),
        ):
            self.widget.set_analysis_tab(index)
            self.app.processEvents()
            tops.append(table.mapTo(self.widget, table.rect().topLeft()).y())
        self.assertEqual(tops[0], tops[1])
        self.assertEqual(tops[1], tops[2])

    def test_header_menu_identifies_the_active_filter(self) -> None:
        self.widget.apply_sample_group_filter("cg_mutant")
        checked = [
            action.text()
            for action in self.widget.build_sample_group_header_menu().actions()
            if action.isChecked()
        ]
        self.assertEqual(checked, ["Mutant"])
        self.widget.apply_sample_group_filter("")
        checked = [
            action.text()
            for action in self.widget.build_sample_group_header_menu().actions()
            if action.isChecked()
        ]
        self.assertEqual(checked, [ALL_CONDITION_GROUPS_LABEL])

    def test_missing_metrics_stay_unavailable_in_all_views(self) -> None:
        self.assertEqual(self.widget.tbl_breed_summary.item(0, 6).text(), "—")
        self.assertEqual(self.widget.tbl_breed_summary.item(0, 8).text(), "—")
        self.widget.set_analysis_tab(2)
        self.app.processEvents()
        self.assertEqual(self.widget.tbl_comparison.item(0, 6).text(), "—")
        self.assertEqual(self.widget.tbl_comparison.item(0, 8).text(), "—")
        self.assertEqual(self.widget.tbl_comparison.item(0, 1).text(), "Mutant")
        self.assertEqual(self.widget.tbl_comparison.item(1, 1).text(), "Control")


if __name__ == "__main__":
    unittest.main()
