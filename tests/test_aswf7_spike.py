"""Короткий всплеск в одной строке не пропадает при сжатии обзора и на карте (первая, последняя строка, граница блока)."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import warnings

import numpy as np
import pytest
from PySide6 import QtWidgets

import awf.io.aswf7_io as io7
from awf.io.aswf7_io import load_aswf7, row_block, write_aswf7
from awf.model.spectrogram import Calibration, Spectrogram

# --- константы ---
N_ROWS = 101
N_CH = 64
SPIKE = 500
CH = 37


# --- хелперы ---
def _write(tmp_path, row) -> str:
    """Записать ASWF7 с одиночным всплеском в строке `row`, колонке CH."""
    counts = np.random.default_rng(11).poisson(1.0, size=(N_ROWS, N_CH)).astype(np.int64)
    counts[row, CH] += SPIKE
    sg = Spectrogram(
        counts=counts,
        calibration=Calibration([0.0, 3.0]),
        time_offsets_s=np.arange(N_ROWS, dtype=np.float64),
        real_time_s=np.ones(N_ROWS),
        live_time_s=np.ones(N_ROWS),
    )
    path = tmp_path / f"spike{row}.aswf"
    write_aswf7(path, sg)
    return str(path)


@pytest.fixture
def limit(monkeypatch):
    """Сжать обзор: k = 11, 10 блоков."""
    monkeypatch.setattr(io7, "OVERVIEW_CELLS", N_CH * 10)


@pytest.fixture
def app():
    """Возвращает QApplication (offscreen)."""
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _load(path):
    """Загрузить ASWF7, подавляя предупреждения."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_aswf7(path)


# --- тесты ---
@pytest.mark.parametrize("row", [0, N_ROWS - 1, 10, 11, 21, 22])
def test_spike_kept_in_overview(tmp_path, limit, row):
    """Всплеск виден в сжатом обзоре: яркость не меньше SPIKE, аргмакс совпадает."""
    ov = _load(_write(tmp_path, row))
    k = row_block(ov)
    assert k == 11

    b = row // k
    assert int(ov.counts[b, CH]) >= SPIKE
    assert int(np.argmax(ov.counts[:, CH])) == b
    # Всплеск — самая яркая ячейка всего обзора
    assert int(ov.counts[:, CH].max()) == int(ov.counts.max())


@pytest.mark.parametrize("row", [0, N_ROWS - 1, 21, 22])
def test_spike_kept_on_map(app, tmp_path, limit, row):
    """Всплеск виден на карте (HeatmapPanel) после дисплей-агрегации."""
    from awf.ui.panels import HeatmapPanel

    ov = _load(_write(tmp_path, row))
    hp = HeatmapPanel()
    hp.DISPLAY_MAX_ROWS = 4
    hp.DISPLAY_MAX_COLS = 16
    hp._unit = "counts"   # карта в отсчётах: свёртка суммой (#UI-244); в cps — среднее, всплеск разбавляется
    hp.set_spectrogram(ov)

    d = np.asarray(hp._disp_counts)
    rb = (row // row_block(ov)) // hp._bt
    cb = CH // hp._bc

    # Дисплей реально агрегирует
    assert hp._bt > 1 and hp._bc > 1
    assert float(d[rb, cb]) >= SPIKE
    # Всплеск — максимум карты
    assert float(d[rb, cb]) == float(d.max())

    hp.close()
