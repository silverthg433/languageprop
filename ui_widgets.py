"""Небольшие переиспользуемые виджеты Qt для перетаскивания файлов."""

from collections.abc import Callable, Iterable

from PyQt5.QtWidgets import QLabel, QTextEdit


def _first_local_file(urls: Iterable[object]) -> str | None:
    for url in urls:
        if url.isLocalFile():  # type: ignore[attr-defined]
            return str(url.toLocalFile())  # type: ignore[attr-defined]
    return None


def _dropped_file(event: object) -> str | None:
    mime = event.mimeData()  # type: ignore[attr-defined]
    if mime.hasUrls():
        return _first_local_file(mime.urls())
    return None


class FileDropTextEdit(QTextEdit):
    """Текстовое поле только для чтения, загружающее перетащенный файл через callback."""

    def __init__(self, on_file: Callable[[str], None], parent=None):
        super().__init__(parent)
        self._on_file = on_file
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if _dropped_file(event) is not None:
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if _dropped_file(event) is not None:
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        path = _dropped_file(event)
        if path is None:
            super().dropEvent(event)
            return
        event.acceptProposedAction()
        self._on_file(path)


class FileDropLabel(QLabel):
    """Метка состояния, принимающая перетащенный файл и передающая его путь."""

    def __init__(self, on_file: Callable[[str], None], text: str = "", parent=None):
        super().__init__(text, parent)
        self._on_file = on_file
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event):
        if _dropped_file(event) is not None:
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if _dropped_file(event) is not None:
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        path = _dropped_file(event)
        if path is None:
            super().dropEvent(event)
            return
        event.acceptProposedAction()
        self._on_file(path)


__all__ = ["FileDropLabel", "FileDropTextEdit"]
