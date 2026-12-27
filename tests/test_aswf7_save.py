import numpy as np
import pytest

from PySide6 import QtWidgets
from awf.io.aswf7_io import load_aswf7, write_aswf7, save_aswf7, Aswf7LiveWriter
from awf._vendor.aswf import AswfWriter, AswfReader, Grid, Spectrum
from awf.model.spectrogram import Calibration, Spectrogram
from awf.ui.main_window import MainWindow
from awf.io.aswf_single_writer import write_aswf
from awf.io.aswf_loader import load_aswf


# ──────────────────────────────────────────────
# Фикстуры
# ──────────────────────────────────────────────

@pytest.fixture
def app():
    """Обеспечивает наличие QApplication (offscreen)."""
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def mock_qmessage(monkeypatch):
    """Монкипатит модальные QMessageBox, собирая вызовы в список."""
    calls: list[str] = []

    def _make(name: str):
        def _fn(*args, **kwargs):
            calls.append(name)
            return QtWidgets.QMessageBox.Ok
        return _fn

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _make("warning"))
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", _make("critical"))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", _make("information"))
    return calls


# ──────────────────────────────────────────────
# Хелпер создания исходного v7-файла
# ──────────────────────────────────────────────

def _source(path):
    """Создаёт ASWF7-файл: 16 каналов, 3 строки, приватное поле 16500."""
    channels = 16
    calibration = [1.0, 2.0]
    metadata = {
        "serial": "TEST-1",
        "fields": {"16500": "org.example.custom.v1"},
    }
    baseline = list(range(16))

    with AswfWriter(
        path,
        channels,
        calibration=calibration,
        metadata=metadata,
        baseline=baseline,
        grids={1: Grid(channels, [1.0, 2.0])},
    ) as w:
        for i in range(3):
            counts = list(range(i, i + channels))
            duration_us = 7_000_000
            end_ticks = 17_000_000_000_000_000 + i * 100_000_000
            w.write(counts, duration_us=duration_us, end_ticks=end_ticks,
                    fields={16500: b"xyz"})


# ──────────────────────────────────────────────
# Тест 1: сохранение поверх себя через окно
# ──────────────────────────────────────────────

def test_save_over_self_through_window(app, tmp_path, mock_qmessage):
    src = tmp_path / "source.aswf"
    _source(src)
    original_bytes = src.read_bytes()

    w = MainWindow()
    w._on_loaded(load_aswf7(str(src)))

    # Три цикла: сохранить поверх себя → перечитать
    for _ in range(3):
        w._do_save_as_aswf(str(src))
        w._on_loaded(load_aswf7(str(src)))

    # Критических ошибок быть не должно
    assert "critical" not in mock_qmessage

    # Байты совпадают с исходными
    assert src.read_bytes() == original_bytes


# ──────────────────────────────────────────────
# Тест 2: сохранение со сменой калибровки через окно
# ──────────────────────────────────────────────

def test_save_with_new_calibration(app, tmp_path, mock_qmessage):
    src = tmp_path / "source.aswf"
    dst = tmp_path / "out.aswf"
    _source(src)

    w = MainWindow()
    w._on_loaded(load_aswf7(str(src)))
    w._apply_new_calibration([5.0, 3.0])
    w._do_save_as_aswf(str(dst))

    assert "critical" not in mock_qmessage

    # Проверка результата через AswfReader
    with AswfReader(dst) as r:
        assert r.channels == 16
        assert r.baseline == tuple(range(16))
        assert r.metadata["serial"] == "TEST-1"

        rows = list(r)
        assert len(rows) == 3
        for row in rows:
            assert row.calibration == (5.0, 3.0)
            assert 16500 in row.fields
            assert row.fields[16500] == b"xyz"

        # Счётчики должны совпадать с источником
        expected = [list(range(i, i + 16)) for i in range(3)]
        actual = [list(rw.counts) for rw in rows]
        assert actual == expected


# ──────────────────────────────────────────────
# Тест 3: конвертация из не-v7 (ASWF single) в v7 через окно
# ──────────────────────────────────────────────

def test_convert_non_v7_through_window(app, tmp_path, mock_qmessage):
    n_ch = 8192
    # Создаём спектр с малыми счётчиками
    counts = np.random.randint(0, 50, size=(1, n_ch), dtype=np.uint16)
    sg = Spectrogram(
        counts=counts,
        calibration=Calibration([1.0, 1.0]),
        time_offsets_s=np.zeros(1), real_time_s=np.ones(1), live_time_s=np.ones(1),
        baseline=np.arange(n_ch, dtype=np.float64),
    )

    src = tmp_path / "single.aswf"
    write_aswf(str(src), sg)

    # Читаем через legacy-лоадер и подаём в окно
    loaded = load_aswf(str(src))

    w = MainWindow()
    w._on_loaded(loaded)
    dst = tmp_path / "converted.aswf"
    w._do_save_as_aswf(str(dst))

    assert "critical" not in mock_qmessage

    # Проверяем результат
    out = load_aswf7(str(dst))
    assert out.counts.shape[1] == n_ch
    assert out.baseline is not None
    assert len(out.baseline) == n_ch


# ──────────────────────────────────────────────
# Тест 4: t0_iso с таймзоной и NaN в real_time_s
# ──────────────────────────────────────────────

def test_t0_iso_timezone_and_nan_real_time(tmp_path):
    sg = Spectrogram(
        counts=np.array([[1, 2, 3, 4]]),
        calibration=Calibration([1.0, 2.0]),
        time_offsets_s=np.zeros(1), live_time_s=np.ones(1),
        baseline=np.array([0.0, 1.0, 2.0, 3.0]),
        t0_iso="2026-12-14T09:00:00+03:00",
        real_time_s=np.array([np.nan]),
    )

    path = tmp_path / "tz.aswf"
    # Не должно упасть
    write_aswf7(path, sg)

    out = load_aswf7(str(path))
    assert out.t0_iso is not None
    assert out.t0_iso.startswith("2026-12-14T06:00:00")


# ──────────────────────────────────────────────
# Тест 5: сохранение live_time_s и real_time_s
# ──────────────────────────────────────────────

def test_live_and_real_time_preserved(tmp_path):
    sg = Spectrogram(
        counts=np.array([[1, 2, 3, 4]]),
        calibration=Calibration([1.0, 2.0]),
        time_offsets_s=np.zeros(1),
        baseline=np.array([0.0, 1.0, 2.0, 3.0]),
        live_time_s=np.array([7.0]),
        real_time_s=np.array([10.0]),
    )

    path = tmp_path / "times.aswf"
    write_aswf7(path, sg)

    out = load_aswf7(str(path))
    assert out.live_time_s[0] == 7.0
    assert out.real_time_s[0] == 10.0


# ──────────────────────────────────────────────
# Тест 6: строка без метки посередине → offsets
# ──────────────────────────────────────────────

def test_row_without_label_mid(tmp_path):
    path = tmp_path / "mid.aswf"
    # Три строки; у средней end_ticks не задаётся.
    # Между первой и третьей — 3600 с.
    with AswfWriter(
        path, 4,
        calibration=[1.0, 2.0],
        metadata={"serial": "MID"},
        baseline=[0, 1, 2, 3],
        grids={1: Grid(4, [1.0, 2.0])},
    ) as w:
        # Строка 0: метка есть
        w.write([1, 2, 3, 4], duration_us=1_000_000,
                end_ticks=1_000_000_000_000_000)
        # Строка 1: метки нет (end_ticks не передаём)
        w.write([5, 6, 7, 8], duration_us=1_000_000)
        # Строка 2: метка есть, на 3600 с позже первой
        w.write([9, 10, 11, 12], duration_us=1_000_000,
                end_ticks=1_000_000_000_000_000 + 3600 * 10**7)

    out = load_aswf7(str(path))
    assert out.t0_iso is not None
    assert out.time_offsets_s[2] > 3500


# ──────────────────────────────────────────────
# Тест 7: Aswf7LiveWriter
# ──────────────────────────────────────────────

def test_live_writer(tmp_path):
    w = Aswf7LiveWriter(tmp_path / "live", started_at=1_700_000_000.0, channels=4)
    path = w.path
    w.write_row([1, 2, 3, 4], 0, 1_700_000_001.0)
    w.close()

    out = load_aswf7(str(path))
    assert out.real_time_s[0] == 1.0

    # Пустой writer — файла не оставляет
    w2 = Aswf7LiveWriter(tmp_path / "empty", started_at=1_700_000_000.0, channels=4)
    empty_path = w2.path
    w2.close()
    assert not empty_path.exists()


# ──────────────────────────────────────────────
# Тест 8: файл с двумя шкалами → UserWarning + load_notes
# ──────────────────────────────────────────────

def test_two_scales_warns(tmp_path):
    path = tmp_path / "two_scales.aswf"
    ch = 8
    with AswfWriter(
        path, ch,
        calibration=[1.0, 2.0],
        metadata={"serial": "SC"},
        baseline=list(range(ch)),
        grids={1: Grid(ch, [10.0, 20.0])},
    ) as w:
        # Строка по шкале 0
        w.write([1, 2, 3, 4, 5, 6, 7, 8],
                duration_us=1_000, end_ticks=1_000, grid=0)
        # Строка по шкале 1 (другая калибровка)
        w.write([9, 10, 11, 12, 13, 14, 15, 16],
                duration_us=1_000, end_ticks=2_000, grid=1)

    with pytest.warns(UserWarning):
        out = load_aswf7(str(path))

    # load_notes должен быть непустым
    assert out.load_notes


def test_return_to_old_calibration_is_written(app, tmp_path, mock_qmessage):
    """Возврат к прежней калибровке пишется в файл."""
    src = tmp_path / "s.aswf"
    _source(src)
    w = MainWindow()
    w._on_loaded(load_aswf7(str(src)))
    w._apply_new_calibration([5.0, 3.0])
    w._do_save_as_aswf(str(src))
    w._apply_new_calibration([1.0, 2.0])
    w._do_save_as_aswf(str(src))
    assert "critical" not in mock_qmessage
    assert list(load_aswf7(src).calibration.coeffs) == [1.0, 2.0]


def test_legacy_over_self_then_recalibrate(app, tmp_path, mock_qmessage):
    """Перезапись legacy-файла поверх себя и повторная калибровка."""
    src = tmp_path / "s.aswf"
    sg = Spectrogram(
        counts=np.ones((1, 8192), dtype=np.uint16),
        calibration=Calibration([1.0, 1.0]),
        time_offsets_s=np.zeros(1),
        real_time_s=np.ones(1),
        live_time_s=np.ones(1),
    )
    write_aswf(str(src), sg)
    w = MainWindow()
    w._on_loaded(load_aswf(str(src)))
    w._do_save_as_aswf(str(src))
    w._apply_new_calibration([5.0, 3.0])
    w._do_save_as_aswf(str(src))
    assert "critical" not in mock_qmessage
    assert list(load_aswf7(src).calibration.coeffs) == [5.0, 3.0]


def test_recalibration_keeps_unseen_scales(app, tmp_path, mock_qmessage):
    """Невидимые масштабы строк сохраняются при перекалибровке."""
    src = tmp_path / "s.aswf"
    with AswfWriter(str(src), 4, calibration=[0.0, 1.0], metadata={}, baseline=[0] * 4,
                    grids={1: Grid(4, [0.0, 3.0])}) as w:
        w.write([1, 2, 3, 4], duration_us=1_000_000, grid=1)
        w.write([1, 2, 3, 4], duration_us=1_000_000, grid=0)
        w.write([1, 2, 3, 4], duration_us=1_000_000, grid=255, calibration=(0.0, 3.0))
        w.write([1, 2, 3, 4], duration_us=1_000_000, grid=255, calibration=(0.0, 7.0))

    with pytest.warns(UserWarning):
        sg = load_aswf7(str(src))

    win = MainWindow()
    win._on_loaded(sg)
    win._apply_new_calibration([0.0, 2.0])
    dst = tmp_path / "d.aswf"
    win._do_save_as_aswf(str(dst))

    assert "critical" not in mock_qmessage
    with AswfReader(str(dst)) as r:
        rows = list(r)
    assert [row.calibration for row in rows] == [(0.0, 2.0), (0.0, 1.0), (0.0, 2.0), (0.0, 7.0)]
    for row in rows:
        assert list(row.counts) == [1, 2, 3, 4]


def test_source_changed_after_open_is_refused(tmp_path):
    """Сохранение отклоняется, если исходный файл заменён."""
    src = tmp_path / "s.aswf"
    _source(src)
    sg = load_aswf7(str(src))
    src.unlink()
    with AswfWriter(str(src), 16, calibration=[1.0], metadata={}, baseline=[0] * 16) as w:
        for _ in range(5):
            w.write([0] * 16, duration_us=1_000_000)
    dst = tmp_path / "d.aswf"
    with pytest.raises(ValueError):
        save_aswf7(dst, sg)
    assert not dst.exists()


def test_source_removed_after_open_is_refused(tmp_path):
    """Сохранение отклоняется, если исходный файл удалён."""
    src = tmp_path / "s.aswf"
    _source(src)
    sg = load_aswf7(str(src))
    src.unlink()
    dst = tmp_path / "d.aswf"
    with pytest.raises(ValueError):
        save_aswf7(dst, sg)
    assert not dst.exists()


def test_torn_source_not_overwritten_with_new_scale(tmp_path):
    """Повреждённый файл не перезаписывается новой калибровкой."""
    lw = Aswf7LiveWriter(tmp_path / "live", started_at=1_700_000_000.0, channels=4)
    lw.write_row([1, 2, 3, 4], 1, 1_700_000_001.0)
    lw.write_row([5, 6, 7, 8], 1, 1_700_000_002.0)
    torn = tmp_path / "torn.aswf"
    torn.write_bytes(lw.path.read_bytes()[:-10])
    lw.close()

    with pytest.warns(UserWarning):
        sg = load_aswf7(str(torn))
    before = torn.read_bytes()
    sg.calibration = Calibration([5.0, 3.0])
    with pytest.raises(ValueError):
        save_aswf7(torn, sg)
    assert torn.read_bytes() == before

    other = tmp_path / "other.aswf"
    save_aswf7(other, sg)
    assert list(load_aswf7(other).calibration.coeffs) == [5.0, 3.0]
    assert torn.read_bytes() == before


def test_unknown_real_time_is_not_written_as_zero(tmp_path):
    """NaN в real_time_s не записывается как ноль."""
    p = tmp_path / "s.aswf"
    sg = Spectrogram(
        counts=np.array([[1, 2, 3, 4]]),
        calibration=Calibration([1.0, 2.0]),
        time_offsets_s=np.zeros(1),
        live_time_s=np.array([10.0]),
        real_time_s=np.array([np.nan]),
        t0_iso="2026-12-14T06:00:00Z",
    )
    write_aswf7(str(p), sg)
    out = load_aswf7(str(p))
    assert out.real_time_s[0] == 10.0
    assert out.t0_iso == "2026-12-14T06:00:00Z"


def test_live_writer_write_failure_closes_quietly(app, tmp_path, mock_qmessage, monkeypatch):
    """Сбой записи в live-writer тихо закрывает файл."""
    from awf._vendor.aswf import _live
    from awf.ui.tab_live import LiveUsbTab

    tab = LiveUsbTab()
    lw = Aswf7LiveWriter(tmp_path, started_at=1_700_000_000.0, channels=4)
    lw.write_row([1, 2, 3, 4], 1, 1_700_000_001.0)

    def boom(*a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_live, "_write_all", boom)
    with pytest.raises(OSError):
        lw.write_row([1, 2, 3, 4], 1, 1_700_000_002.0)

    tab._writer = lw
    tab._stop_record()
    assert mock_qmessage == []
    assert lw._writer.closed
    assert lw.path.exists()


def test_live_writer_close_failure_releases_handle(tmp_path, monkeypatch):
    """Сбой close освобождает дескриптор файла."""
    from awf._vendor.aswf import _live

    lw = Aswf7LiveWriter(tmp_path, started_at=1_700_000_000.0, channels=4)
    lw.write_row([1, 2, 3, 4], 1, 1_700_000_001.0)

    def boom(*a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_live, "_write_all", boom)
    with pytest.raises(OSError):
        lw.close()
    assert lw._writer.closed
