"""Изолированный предварительный просмотр без аналитики и экспорта."""
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from awf.ui.colormaps import get_colormap
from awf.ui.i18n import tr


class LoadPreview(QtWidgets.QDialog):
    def __init__(self, parent, path):
        super().__init__(parent)
        self.setWindowModality(QtCore.Qt.WindowModality.WindowModal)
        self.setWindowTitle(f"{tr('Предпросмотр')} — {Path(path).name}")
        layout = QtWidgets.QVBoxLayout(self)
        self.caption = QtWidgets.QLabel()
        layout.addWidget(self.caption)
        self.image = QtWidgets.QLabel()
        self.image.setMinimumSize(560, 240)
        self.image.setScaledContents(True)
        self.image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        layout.addWidget(self.image, 1)
        layout.addWidget(QtWidgets.QLabel(tr("Каналы →   Строки ↓   Цвет — логарифм числа отсчётов")))
        layout.addWidget(QtWidgets.QLabel(tr("Выборка может пропустить события. Идёт полная проверка файла.")))
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        layout.addWidget(self.progress)
        cancel = QtWidgets.QPushButton(tr("Отменить загрузку"))
        cancel.clicked.connect(self.reject)
        layout.addWidget(cancel, 0, QtCore.Qt.AlignmentFlag.AlignRight)
        self.resize(740, 460)
        self.palette_rgb = get_colormap("inferno").getLookupTable(nPts=256, alpha=False)

    def display(self, image, extent, whole):
        template = (tr("Весь файл · выборка {n} из {total} строк") if whole else
                    tr("Начало файла · выборка {n} из первых {total} строк"))
        self.caption.setText(template.format(n=len(image), total=extent))
        values = np.log1p(image.astype(np.float64))
        pixels = np.clip(values * (255 / max(1., values.max())), 0, 255).astype(np.uint8)
        rgb = np.ascontiguousarray(self.palette_rgb[pixels])
        h, w = pixels.shape
        frame = QtGui.QImage(rgb.data, w, h, rgb.strides[0], QtGui.QImage.Format_RGB888)
        self.image.setPixmap(QtGui.QPixmap.fromImage(frame.copy()))
        self.show()
