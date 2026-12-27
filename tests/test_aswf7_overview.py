"""Автосжатие по масштабу (длинный ASWF v7): инварианты обзора, дочитки участка, сохранения и анализа."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest
from PySide6 import QtWidgets

import awf.io.aswf7_io as io7
from awf.io.aswf7_io import load_aswf7, load_aswf7_range, row_block, save_aswf7, write_aswf7
from awf.model.spectrogram import Calibration, Spectrogram

N_ROWS = 103
N_CH = 64
LIMIT = N_CH * 20


def _make_sg(big: bool) -> Spectrogram:
    """Создаёт тестовый спектрограмму с Poisson-счётами."""
    rng = np.random.default_rng(7)
    counts = rng.poisson(3.0, size=(N_ROWS, N_CH)).astype(np.int64)
    if big:
        counts[50, 10] = 70_000
    live = np.round(rng.uniform(0.5, 1.5, N_ROWS), 6)
    real = live + 0.25
    offsets = np.concatenate([[0.0], np.cumsum(real)[:-1]])
    temperature = np.linspace(20.0, 25.0, N_ROWS)
    temperature[::7] = np.nan
    return Spectrogram(
        counts=counts,
        calibration=Calibration([0.5, 3.0]),
        time_offsets_s=offsets,
        real_time_s=real,
        live_time_s=live,
        t0_iso="2026-12-14T06:00:00Z",
        temperature_c=temperature,
    )


@pytest.fixture(params=[False, True], ids=["u16", "u32"])
def src(tmp_path, request):
    """Записывает длинный ASWF и возвращает путь."""
    p = tmp_path / "long.aswf"
    write_aswf7(p, _make_sg(request.param))
    return p


@pytest.fixture
def limit(monkeypatch):
    """Подменяет порог OVERVIEW_CELLS на тестовое значение."""
    monkeypatch.setattr(io7, "OVERVIEW_CELLS", LIMIT)
    return LIMIT


def _load(path, **kw):
    """Читает ASWF, подавляя предупреждения."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_aswf7(path, **kw)


@pytest.fixture
def app():
    """Возвращает единственное QApplication."""
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def no_dialogs(monkeypatch):
    """Перехватывает диалоги QMessageBox, возвращая список вызванных методов."""
    calls: list[str] = []
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QtWidgets.QMessageBox, name,
            lambda *a, _n=name, _c=calls: (_c.append(_n), QtWidgets.QMessageBox.Ok)[1],
        )
    return calls


# --- Тесты ---


def test_overview_sums_equal_all_rows(src, limit):
    """Суммы по блокам обзора равны суммам всех строк полноразмерного чтения."""
    full = _load(src, overview=False)
    ov = _load(src)
    assert row_block(full) == 1
    assert row_block(ov) == 6
    assert ov.counts.shape == (18, N_CH)
    assert ov.row_count == N_ROWS

    assert np.array_equal(
        ov.counts.sum(axis=0, dtype=np.int64),
        full.counts.sum(axis=0, dtype=np.int64),
    )
    for b in range(18):
        sl = slice(b * 6, (b + 1) * 6)
        assert np.array_equal(
            ov.counts[b].astype(np.int64),
            full.counts[sl].sum(axis=0, dtype=np.int64),
        )
        assert ov.live_time_s[b] == pytest.approx(full.live_time_s[sl].sum(), abs=1e-9)
        assert ov.real_time_s[b] == pytest.approx(full.real_time_s[sl].sum(), abs=1e-9)

    assert np.allclose(ov.time_offsets_s, full.time_offsets_s[::6], rtol=0, atol=1e-9)
    assert ov.live_time_s.sum() == pytest.approx(full.live_time_s.sum(), abs=1e-6)
    assert ov.real_time_s.sum() == pytest.approx(full.real_time_s.sum(), abs=1e-6)


def test_range_equals_rows_of_full_read(src, limit):
    """Дочитанный участок идентичен соответствующим строкам полного чтения."""
    ov = _load(src)
    full = _load(src, overview=False)
    for lo, hi in [(0, 1), (3, 6), (17, 18), (15, 18)]:
        r = load_aswf7_range(ov, lo, hi)
        a, b = lo * 6, min(N_ROWS, hi * 6)
        assert r.row_range == (a, b)
        assert row_block(r) == 1
        assert r.counts.dtype == full.counts.dtype
        assert r.counts.tobytes() == full.counts[a:b].tobytes()
        assert np.array_equal(r.live_time_s, full.live_time_s[a:b])
        assert np.array_equal(r.real_time_s, full.real_time_s[a:b])
        assert np.array_equal(r.time_offsets_s, full.time_offsets_s[a:b])
        np.testing.assert_array_equal(r.temperature_c, full.temperature_c[a:b])


def test_range_longer_than_limit_refused(src, limit):
    """Запрос участка, превышающего лимит, вызывает ValueError."""
    ov = _load(src)
    with pytest.raises(ValueError):
        load_aswf7_range(ov, 0, 4)


def test_range_refused_when_source_changed(src, limit):
    """Дочитка после модификации файла бросает ValueError с сообщением."""
    ov = _load(src)
    with open(src, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="изменён"):
        load_aswf7_range(ov, 0, 1)


def test_write_refuses_overview(src, limit, tmp_path):
    """write_aswf7 на объекте обзора бросает ValueError."""
    ov = _load(src)
    out = tmp_path / "w.aswf"
    with pytest.raises(ValueError):
        write_aswf7(out, ov)
    assert not out.exists()


def test_save_overview_writes_all_source_rows(src, limit, tmp_path):
    """save_aswf7 копирует исходный файл (или переписывает калибровку)."""
    full = _load(src, overview=False)
    ov = _load(src)

    out1 = tmp_path / "same.aswf"
    save_aswf7(out1, ov)
    assert out1.read_bytes() == Path(src).read_bytes()

    ov.calibration = Calibration([1.0, 2.0])
    out2 = tmp_path / "recal.aswf"
    save_aswf7(out2, ov)
    back = _load(out2, overview=False)
    assert back.n_slices == N_ROWS
    assert back.counts.tobytes() == full.counts.tobytes()
    assert list(back.calibration.coeffs) == [1.0, 2.0]

    r = load_aswf7_range(_load(src), 2, 4)
    out3 = tmp_path / "range.aswf"
    save_aswf7(out3, r)
    assert out3.read_bytes() == Path(src).read_bytes()


def test_analysis_numbers_do_not_depend_on_scale(src, limit):
    """Спектры, времена и ставки не зависят от масштаба сжатия."""
    full = _load(src, overview=False)
    ov = _load(src)
    for lo, hi in [(0, 18), (2, 5), (17, 18)]:
        a, b = lo * 6, min(N_ROWS, hi * 6)
        assert np.array_equal(ov.sum_spectrum(lo, hi), full.sum_spectrum(a, b))
        assert ov.live_time_total(lo, hi) == pytest.approx(full.live_time_total(a, b), abs=1e-9)
        rate_ov = ov.sum_spectrum(lo, hi).sum() / ov.live_time_total(lo, hi)
        rate_full = full.sum_spectrum(a, b).sum() / full.live_time_total(a, b)
        assert rate_ov == pytest.approx(rate_full, rel=1e-12)
    assert np.array_equal(ov.total_spectrum(), full.total_spectrum())


def test_short_file_reads_as_before(tmp_path):
    """Файл короче порога читается без сжатия, как раньше."""
    sg = _make_sg(False)
    p = tmp_path / "short.aswf"
    write_aswf7(p, sg)
    a = _load(p)
    b = _load(p, overview=False)
    assert row_block(a) == 1
    assert a.counts.dtype == np.uint16
    assert a.counts.tobytes() == b.counts.tobytes()
    assert np.array_equal(a.counts.astype(np.int64), sg.counts)
    assert np.array_equal(a.live_time_s, b.live_time_s)
    assert a.n_slices == N_ROWS


def test_window_shows_compression_and_refuses_row_functions(app, src, limit, no_dialogs, monkeypatch):
    """Окно показывает сжатие, отказывается от построчных функций, поддерживает навигацию."""
    from awf.ui.main_window import MainWindow
    import awf.ui.view3d as v3d

    ov = _load(src)
    w = MainWindow()
    w._on_loaded(ov, quiet=True)

    assert w._overview_ctl.compressed()
    assert "сжато" in w._overview_ctl._label.text()
    assert not w._overview_ctl._label.isHidden()
    assert w._analytics._sg is None
    assert w._view3d._rows_compressed is True

    def _boom(*a, **k):
        raise AssertionError("transient on overview")

    real_transient = v3d.find_transient_peaks
    monkeypatch.setattr(v3d, "find_transient_peaks", _boom)
    w._view3d._peaks_cache_key = None
    w._view3d._found_peaks()
    monkeypatch.setattr(v3d, "find_transient_peaks", real_transient)   # в полном разрешении транзиенты считаются

    before = len(no_dialogs)
    w._on_segments_action()
    assert no_dialogs[before:] == ["information"]

    r = load_aswf7_range(ov, 1, 3)
    w._overview_ctl._pending = r
    w._on_loaded(r, quiet=True)
    assert not w._overview_ctl.compressed()
    assert w._overview_ctl.overview is ov
    assert "7\u201318" in w._overview_ctl._label.text()
    assert w._view3d._rows_compressed is False

    w._overview_ctl.back_to_overview()
    assert w._overview_ctl.compressed()
    assert w._sg_full is ov

    w.close()
