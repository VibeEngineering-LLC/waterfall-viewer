"""Автосжатие по масштабу: длинный ASWF v7 показывается сжатым обзором, приближённый участок дочитывается полностью."""

from __future__ import annotations

import math

from PySide6 import QtCore, QtWidgets

from awf.io.aswf7_io import OVERVIEW_CELLS, load_aswf7_range, row_block
from awf.ui.i18n import tr


class RangeThread(QtCore.QThread):
    """Фоновое дочитывание диапазона строк из обзорного файла."""

    loaded = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, overview, lo: int, hi: int, parent=None):
        super().__init__(parent)
        self._overview = overview
        self._lo = lo
        self._hi = hi

    def run(self) -> None:
        try:
            sg = load_aswf7_range(self._overview, self._lo, self._hi,
                                  cancelled=self.isInterruptionRequested)
            if not self.isInterruptionRequested():
                self.loaded.emit(sg)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.failed.emit(f"{type(exc).__name__}: {exc}")


class OverviewController(QtCore.QObject):
    """Управляет переключением обзор ↔ полное разрешение."""

    def __init__(self, win):
        super().__init__(win)
        self._win = win
        self.overview = None
        self._pending = None
        self._thread = None

        self._label = QtWidgets.QLabel(win)
        self._label.setStyleSheet("color: #e0a030; font-weight: bold;")
        self._label.hide()

        self._button = QtWidgets.QPushButton(tr("К обзору"), win)
        self._button.hide()
        self._button.clicked.connect(self.back_to_overview)

        win.statusBar().addPermanentWidget(self._label)
        win.statusBar().addPermanentWidget(self._button)

        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(400)
        self._timer.timeout.connect(self._check_zoom)

        win._heatmap._plot.getViewBox().sigRangeChanged.connect(self._on_range_changed)

    # --- сигналы вьюбокса ---

    def _on_range_changed(self, *args) -> None:
        self._timer.start()

    # --- состояние ---

    def compressed(self) -> bool:
        """True, если загруженный файл сжат (обзор)."""
        if self._win._sg_full is None:
            return False
        return row_block(self._win._sg_full) > 1

    def on_loaded(self, sg) -> None:
        """Вызывается окном при показе нового спектрограмма."""
        if sg is self._pending:
            self._pending = None
        elif row_block(sg) > 1:
            self.overview = sg
        else:
            self.overview = None
        self._update_label(sg)

    def after_loaded(self) -> None:
        """После показа: подсказка по аналитике при обзоре."""
        if self.compressed():
            self._win._analytics._status.setText(
                tr("Аналитика по срезам — только в полном разрешении: приблизьте карту.")
            )

    # --- подписи ---

    def _update_label(self, sg) -> None:
        if row_block(sg) > 1:
            m = sg.n_slices
            self._label.setText(
                tr("Обзор, сжато по времени: 1 строка = {k} записей ({n} → {m}). Приблизьте карту — участок дочитается в полном разрешении.")
                .format(k=row_block(sg), n=sg.row_count, m=m)
            )
            self._label.setToolTip(
                tr("Сегментация, аналитика срезов и транзиентные пики — только в полном разрешении.")
            )
            self._label.show()
            self._button.hide()
        elif self.overview is not None:
            a, b = sg.row_range
            self._label.setText(
                tr("Полное разрешение: записи {a}–{b} из {n}").format(a=a + 1, b=b, n=sg.row_count)
            )
            self._label.setToolTip("")
            self._label.show()
            self._button.show()
        else:
            self._label.hide()
            self._button.hide()

    # --- авто-дочитывание ---

    def _current_range(self):
        if self.overview is None or not self.compressed():
            return
        hm = self._win._heatmap
        if hm._sg is None:
            return
        ns = hm._sg.n_slices
        (_x, (y0, y1)) = hm._plot.getViewBox().viewRange()
        lo = max(0, int(math.floor(min(y0, y1) * hm._t_scale)))
        hi = min(ns, int(math.ceil(max(y0, y1) * hm._t_scale)))
        if hi <= lo or hi - lo >= ns:
            return
        k = row_block(self.overview)
        ch = int(self.overview.row_index["channels"])
        if (hi - lo) * k * ch > OVERVIEW_CELLS:
            return
        return lo, hi

    def _check_zoom(self) -> None:
        target = self._current_range()
        if target is not None and self._thread is None:
            self._start(*target)

    def _start(self, lo, hi) -> None:
        """Запускает фоновое чтение диапазона."""
        self.overview.calibration = self._win._sg.calibration
        self._win.statusBar().showMessage(tr("Дочитываю участок в полном разрешении…"))
        t = RangeThread(self.overview, lo, hi, parent=self)
        t.loaded.connect(self._on_range_loaded)
        t.failed.connect(self._on_range_failed)
        t.finished.connect(self._on_thread_finished)
        t.finished.connect(t.deleteLater)
        self._thread = t
        t.start()

    def shutdown(self) -> None:
        self._timer.stop()
        self.overview = None
        worker, self._thread = self._thread, None
        if worker is not None:
            worker.requestInterruption()
            worker.wait()

    @QtCore.Slot()
    def _on_thread_finished(self) -> None:
        if self.sender() is self._thread:
            worker, self._thread = self._thread, None
            if self.overview is not None and (worker._overview is not self.overview or
                                              self._current_range() != (worker._lo, worker._hi)):
                self._timer.start()

    @QtCore.Slot(object)
    def _on_range_loaded(self, sg) -> None:
        if self._thread is None or self.sender() is not self._thread or self._thread._overview is not self.overview:
            return
        if self._current_range() != (self._thread._lo, self._thread._hi):
            self._win.statusBar().clearMessage()
            return
        sg.calibration = self.overview.calibration = self._win._sg.calibration
        self._pending = sg
        self._win._on_loaded(sg, quiet=True)

    @QtCore.Slot(str)
    def _on_range_failed(self, message: str) -> None:
        if self._thread is None or self.sender() is not self._thread or self._thread._overview is not self.overview:
            return
        self._win.statusBar().showMessage(tr("Не удалось дочитать участок: ") + message)

    # --- возврат к обзору ---

    def back_to_overview(self) -> None:
        """Показать сжатый обзор обратно."""
        if self.overview is None or self.compressed():
            return
        if self._win._sg is not None:
            self.overview.calibration = self._win._sg.calibration
        self._win._on_loaded(self.overview, quiet=True)

    # --- отказ в операции ---

    def refuse(self, title: str) -> bool:
        """Если файл сжат — показать подсказку и вернуть True."""
        if self.compressed():
            QtWidgets.QMessageBox.information(
                self._win, title,
                tr("Только в полном разрешении: приблизьте карту, участок дочитается из файла.")
            )
            return True
        return False

    # --- после сохранения ---

    def after_save(self, sg_full) -> None:
        """Синхронизировать метаданные обзора после сохранения полного файла."""
        if self.overview is not None and sg_full is not self.overview:
            for name in ("source_fingerprint", "source_calibration", "grid_key"):
                val = getattr(sg_full, name, None)
                if val is not None:
                    setattr(self.overview, name, val)
