"""Small flat icons drawn with QPainter, so the UI needs no image assets."""

from collections.abc import Callable

from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF

ICON_SIZE = 64
DEFAULT_COLOR = "#3b5b86"
PRIMARY_COLOR = "#ffffff"

DrawFn = Callable[[QPainter, QColor], None]


def _make_icon(draw: DrawFn, color: str) -> QIcon:
    pixmap = QPixmap(ICON_SIZE, ICON_SIZE)
    pixmap.fill(Qt.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(color))
    pen.setWidthF(4.5)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    painter.setPen(pen)
    painter.setBrush(Qt.NoBrush)

    draw(painter, QColor(color))
    painter.end()
    return QIcon(pixmap)


def _draw_folder(painter: QPainter, color: QColor) -> None:
    painter.drawRoundedRect(QRectF(10, 24, 44, 28), 6, 6)
    painter.drawPolyline(
        QPolygonF([QPointF(10, 26), QPointF(25, 26), QPointF(31, 32)])
    )


def _draw_search(painter: QPainter, color: QColor) -> None:
    painter.drawEllipse(QRectF(13, 13, 28, 28))
    painter.drawLine(QPointF(37, 37), QPointF(51, 51))


def _draw_play(painter: QPainter, color: QColor) -> None:
    painter.setBrush(color)
    painter.drawPolygon(QPolygonF([QPointF(21, 15), QPointF(50, 32), QPointF(21, 49)]))


def _draw_save(painter: QPainter, color: QColor) -> None:
    painter.drawLine(QPointF(32, 11), QPointF(32, 37))
    painter.drawPolyline(
        QPolygonF([QPointF(20, 27), QPointF(32, 39), QPointF(44, 27)])
    )
    painter.drawPolyline(
        QPolygonF(
            [QPointF(14, 41), QPointF(14, 52), QPointF(50, 52), QPointF(50, 41)]
        )
    )


def _draw_chart(painter: QPainter, color: QColor) -> None:
    painter.drawLine(QPointF(12, 52), QPointF(52, 52))
    painter.drawLine(QPointF(21, 52), QPointF(21, 34))
    painter.drawLine(QPointF(32, 52), QPointF(32, 24))
    painter.drawLine(QPointF(43, 52), QPointF(43, 15))


def _draw_calculator(painter: QPainter, color: QColor) -> None:
    painter.drawRoundedRect(QRectF(15, 9, 34, 46), 6, 6)
    painter.drawLine(QPointF(23, 20), QPointF(41, 20))
    for x in (23, 32, 41):
        for y in (31, 41):
            painter.setBrush(color)
            painter.drawEllipse(QPointF(x, y), 2.4, 2.4)
            painter.setBrush(Qt.NoBrush)


def folder_icon(color: str = DEFAULT_COLOR) -> QIcon:
    return _make_icon(_draw_folder, color)


def search_icon(color: str = DEFAULT_COLOR) -> QIcon:
    return _make_icon(_draw_search, color)


def play_icon(color: str = DEFAULT_COLOR) -> QIcon:
    return _make_icon(_draw_play, color)


def save_icon(color: str = DEFAULT_COLOR) -> QIcon:
    return _make_icon(_draw_save, color)


def chart_icon(color: str = DEFAULT_COLOR) -> QIcon:
    return _make_icon(_draw_chart, color)


def calculator_icon(color: str = DEFAULT_COLOR) -> QIcon:
    return _make_icon(_draw_calculator, color)


__all__ = [
    "DEFAULT_COLOR",
    "PRIMARY_COLOR",
    "calculator_icon",
    "chart_icon",
    "folder_icon",
    "play_icon",
    "save_icon",
    "search_icon",
]
