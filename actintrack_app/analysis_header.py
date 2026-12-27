"""Grouped measurement headers for the Analysis tables.

This module owns header painting and geometry only. It does not load
analysis data or change scientific values.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QPoint, QRect, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QPolygon
from PyQt6.QtWidgets import QHeaderView, QWidget

from actintrack_app.gui_styles import (
    COLOR_CONTROL_BACKGROUND,
    COLOR_CONTROL_TEXT,
    COLOR_HINT,
    COLOR_HINT_MUTED,
    COLOR_WORKSPACE_DIVIDER,
    FONT_SIZE_HINT,
    FONT_SIZE_SMALL,
)

GROUPED_HEADER_PARENT_HEIGHT = 22
GROUPED_HEADER_UNIT_HEIGHT = 20
GROUPED_HEADER_HEIGHT = GROUPED_HEADER_PARENT_HEIGHT + GROUPED_HEADER_UNIT_HEIGHT

MEASUREMENT_HEADER_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("General Movement", ("px/frame", "µm/s")),
    ("Optical Flow", ("px/frame", "µm/s")),
    ("Toward Nucleus", ("px/frame", "µm/s")),
    ("F-actin Orientation", ("°",)),
    ("Video F-actin Orientation pooled", ("°",)),
    ("Video F-actin Orientation equal-frame", ("°",)),
)


@dataclass(frozen=True)
class AnalysisHeaderGroup:
    """One parent heading spanning one or more independent data columns."""

    title: str
    start: int
    span: int
    sublabels: tuple[str, ...] = ()

    @property
    def standalone(self) -> bool:
        return self.span == 1 and not self.sublabels

    @property
    def columns(self) -> range:
        return range(self.start, self.start + self.span)


def measurement_header_groups(
    standalone_titles: list[str] | tuple[str, ...],
) -> tuple[AnalysisHeaderGroup, ...]:
    """Build standalone identifier columns plus the shared measurement groups."""
    groups: list[AnalysisHeaderGroup] = [
        AnalysisHeaderGroup(title, index, 1)
        for index, title in enumerate(standalone_titles)
    ]
    column = len(standalone_titles)
    for title, units in MEASUREMENT_HEADER_GROUPS:
        groups.append(AnalysisHeaderGroup(title, column, len(units), units))
        column += len(units)
    return tuple(groups)


class GroupedAnalysisHeader(QHeaderView):
    """Two-level header aligned to the table's existing logical columns."""

    def __init__(
        self,
        groups: tuple[AnalysisHeaderGroup, ...],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._groups = groups
        self.setSectionsClickable(True)
        self.setHighlightSections(False)
        self.setSortIndicatorShown(True)
        self.setDefaultAlignment(
            Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter
        )
        self.setMinimumHeight(GROUPED_HEADER_HEIGHT)
        self.sectionResized.connect(self._on_section_geometry_changed)
        self.sectionMoved.connect(self._on_section_geometry_changed)
        self.sortIndicatorChanged.connect(self._on_section_geometry_changed)

    def groups(self) -> tuple[AnalysisHeaderGroup, ...]:
        return self._groups

    def sizeHint(self) -> QSize:  # noqa: N802
        hint = super().sizeHint()
        hint.setHeight(max(hint.height(), GROUPED_HEADER_HEIGHT))
        return hint

    def _on_section_geometry_changed(self, *_args) -> None:
        self.viewport().update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        painter.fillRect(event.rect(), QColor(COLOR_CONTROL_BACKGROUND))
        for group in self._groups:
            self._paint_group(painter, group)
        painter.end()

    def _column_rect(self, logical_index: int, *, top: int, height: int) -> QRect | None:
        if self.isSectionHidden(logical_index):
            return None
        width = self.sectionSize(logical_index)
        if width <= 0:
            return None
        return QRect(self.sectionViewportPosition(logical_index), top, width, height)

    def _group_rect(self, group: AnalysisHeaderGroup, *, top: int, height: int) -> QRect | None:
        rects = [
            rect
            for column in group.columns
            if (rect := self._column_rect(column, top=top, height=height)) is not None
        ]
        if not rects:
            return None
        left = min(rect.left() for rect in rects)
        right = max(rect.right() for rect in rects)
        return QRect(left, top, right - left + 1, height)

    def _paint_group(self, painter: QPainter, group: AnalysisHeaderGroup) -> None:
        full = self._group_rect(group, top=0, height=GROUPED_HEADER_HEIGHT)
        if full is None:
            return
        painter.save()
        painter.setClipRect(full)
        painter.fillRect(full, QColor(COLOR_CONTROL_BACKGROUND))
        grid = QPen(QColor(COLOR_WORKSPACE_DIVIDER))
        grid.setWidth(1)
        painter.setPen(grid)
        painter.drawLine(full.bottomLeft(), full.bottomRight())
        painter.drawLine(full.topRight(), full.bottomRight())

        if group.standalone:
            self._draw_label(
                painter,
                full.adjusted(6, 0, -6, 0),
                group.title,
                color=COLOR_CONTROL_TEXT,
                size=FONT_SIZE_HINT,
                bold=True,
                align=Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            )
            self._draw_sort_indicator(painter, group.start, full)
        else:
            parent = QRect(full.left(), 0, full.width(), GROUPED_HEADER_PARENT_HEIGHT)
            painter.drawLine(parent.bottomLeft(), parent.bottomRight())
            self._draw_label(
                painter,
                parent.adjusted(4, 0, -4, 0),
                group.title,
                color=COLOR_CONTROL_TEXT,
                size=FONT_SIZE_HINT,
                bold=True,
                align=Qt.AlignmentFlag.AlignCenter | Qt.AlignmentFlag.AlignVCenter,
            )
            for offset, column in enumerate(group.columns):
                unit_rect = self._column_rect(
                    column,
                    top=GROUPED_HEADER_PARENT_HEIGHT,
                    height=GROUPED_HEADER_UNIT_HEIGHT,
                )
                if unit_rect is None:
                    continue
                if offset:
                    painter.drawLine(unit_rect.topLeft(), unit_rect.bottomLeft())
                label = (
                    group.sublabels[offset]
                    if offset < len(group.sublabels)
                    else ""
                )
                self._draw_label(
                    painter,
                    unit_rect.adjusted(4, 0, -12, 0),
                    label,
                    color=COLOR_HINT_MUTED,
                    size=FONT_SIZE_SMALL,
                    bold=False,
                    align=Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                )
                self._draw_sort_indicator(painter, column, unit_rect)
        painter.restore()

    def _draw_label(
        self,
        painter: QPainter,
        rect: QRect,
        text: str,
        *,
        color: str,
        size: int,
        bold: bool,
        align: Qt.AlignmentFlag,
    ) -> None:
        font = QFont(self.font())
        font.setPixelSize(size)
        font.setBold(bold)
        painter.setFont(font)
        painter.setPen(QColor(color))
        elided = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, max(0, rect.width())
        )
        painter.drawText(rect, int(align), elided)

    def _draw_sort_indicator(
        self, painter: QPainter, logical_index: int, rect: QRect
    ) -> None:
        if not self.isSortIndicatorShown():
            return
        if self.sortIndicatorSection() != logical_index:
            return
        ascending = self.sortIndicatorOrder() == Qt.SortOrder.AscendingOrder
        cx = rect.right() - 8
        cy = rect.center().y()
        if ascending:
            points = QPolygon(
                [QPoint(cx - 4, cy + 2), QPoint(cx + 4, cy + 2), QPoint(cx, cy - 3)]
            )
        else:
            points = QPolygon(
                [QPoint(cx - 4, cy - 2), QPoint(cx + 4, cy - 2), QPoint(cx, cy + 3)]
            )
        painter.setBrush(QColor(COLOR_HINT))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawPolygon(points)
        painter.setBrush(Qt.BrushStyle.NoBrush)
