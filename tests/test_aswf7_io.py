import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

from awf.io.aswf7_io import is_aswf7, load_aswf7, write_aswf7, Aswf7LiveWriter
from awf.model.spectrogram import Calibration, Spectrogram
from awf.ui.main_window import load_spectrogram


# ---------------------------------------------------------------------------
# Фикстура-хелпер
# ---------------------------------------------------------------------------

def _sg():
    """Создаёт эталонный Spectrogram: 3 строки × 1024 канала."""
    counts = np.zeros((3, 1024), dtype=np.int64)
    counts[0] = 1
    counts[1] = 2
    counts[2] = 3
    # Одно значение превышает uint16, чтобы проверить расширение типов
    counts[2, 999] = 70_000

    baseline = np.arange(1024, dtype=np.int64)
    temperature = np.array([21.5, np.nan, 22.0])
    dose = np.array([0.12, 0.13, np.nan])
    gps = np.array([[10.0, 20.0], [np.nan, np.nan], [-5.5, 30.25]])

    return Spectrogram(
        counts=counts,
        calibration=Calibration([1.5, 2.25]),
        time_offsets_s=np.array([0.0, 10.0, 20.0]),
        real_time_s=np.array([10.0, 10.0, 10.0]),
        live_time_s=np.array([10.0, 10.0, 10.0]),
        t0_iso="2026-12-14T06:00:00Z",
        baseline=baseline,
        temperature_c=temperature,
        dose_rate_usv_h=dose,
        gps_track=gps,
    )


# ---------------------------------------------------------------------------
# 1. Полный roundtrip
# ---------------------------------------------------------------------------

def test_roundtrip(tmp_path: Path):
    sg = _sg()
    out = tmp_path / "full.aswf7"
    write_aswf7(out, sg)

    # Файл опознаётся как ASWF7
    assert is_aswf7(out)

    loaded = load_aswf7(out)

    # counts совпадают точно
    np.testing.assert_array_equal(loaded.counts, sg.counts)

    # Калибровка
    assert list(loaded.calibration.coeffs) == [1.5, 2.25]

    # real_time_s
    np.testing.assert_array_equal(loaded.real_time_s, sg.real_time_s)

    # time_offsets_s с допуском
    np.testing.assert_allclose(loaded.time_offsets_s, [0.0, 10.0, 20.0], atol=1e-3)

    # t0_iso
    assert loaded.t0_iso == "2026-12-14T06:00:00Z"

    # baseline
    np.testing.assert_array_equal(loaded.baseline, sg.baseline)

    # temperature / dose / gps — с учётом NaN
    np.testing.assert_allclose(loaded.temperature_c, sg.temperature_c, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(loaded.dose_rate_usv_h, sg.dose_rate_usv_h, rtol=1e-6, equal_nan=True)
    np.testing.assert_allclose(loaded.gps_track, sg.gps_track, equal_nan=True)


# ---------------------------------------------------------------------------
# 2. Отсутствие необязательных рядов
# ---------------------------------------------------------------------------

def test_missing_optional_fields(tmp_path: Path):
    counts = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int64)
    sg = Spectrogram(
        counts=counts,
        calibration=Calibration([1.0]),
        time_offsets_s=np.array([0.0, 10.0]),
        real_time_s=np.array([5.0, 5.0]),
        live_time_s=np.array([5.0, 5.0]),
        t0_iso=None,
        baseline=None,
        temperature_c=None,
        dose_rate_usv_h=None,
        gps_track=None,
    )
    out = tmp_path / "minimal.aswf7"
    write_aswf7(out, sg)

    loaded = load_aswf7(out)
    assert loaded.t0_iso is None
    assert loaded.baseline is None
    assert loaded.temperature_c is None
    assert loaded.dose_rate_usv_h is None
    assert loaded.gps_track is None
    # без t0 метки времени не пишутся: смещения восстанавливаются по длительностям
    np.testing.assert_allclose(loaded.time_offsets_s, [0.0, 5.0], atol=1e-3)


# ---------------------------------------------------------------------------
# 3. Перезапись существующего файла, .tmp не остаётся
# ---------------------------------------------------------------------------

def test_overwrite_no_tmp_left(tmp_path: Path):
    sg = _sg()
    out = tmp_path / "rw.aswf7"
    write_aswf7(out, sg)

    # Повторная запись поверх
    write_aswf7(out, sg)

    assert out.exists()
    # Временного файла быть не должно
    assert not out.with_suffix(".tmp").exists()
    assert not (tmp_path / "rw.aswf7.tmp").exists()


# ---------------------------------------------------------------------------
# 4. Отрицательные counts → ValueError, файл не создан
# ---------------------------------------------------------------------------

def test_negative_counts_raises(tmp_path: Path):
    bad = np.array([[-1, 2, 3], [4, 5, 6]], dtype=np.int64)
    sg = Spectrogram(
        counts=bad,
        calibration=Calibration([1.0]),
        time_offsets_s=np.array([0.0, 10.0]),
        real_time_s=np.array([1.0, 1.0]),
        live_time_s=np.array([1.0, 1.0]),
    )
    out = tmp_path / "neg.aswf7"

    with pytest.raises(ValueError):
        write_aswf7(out, sg)

    # Целевой файл не должен появиться
    assert not out.exists()
    # Временного файла тоже
    assert not out.with_suffix(".tmp").exists()


# ---------------------------------------------------------------------------
# 5. max_slices ограничивает число строк
# ---------------------------------------------------------------------------

def test_max_slices(tmp_path: Path):
    sg = _sg()
    out = tmp_path / "sliced.aswf7"
    write_aswf7(out, sg)

    loaded = load_aswf7(out, max_slices=2)
    assert loaded.counts.shape[0] == 2


# ---------------------------------------------------------------------------
# 6. load_spectrogram открывает v7 и v3
# ---------------------------------------------------------------------------

def test_load_spectrogram_v7_and_v3(tmp_path: Path):
    from awf.io.aswf_single_writer import write_aswf

    # --- v7 ---
    sg = _sg()
    p7 = tmp_path / "v7.aswf"
    write_aswf7(p7, sg)
    res7 = load_spectrogram(str(p7))
    assert res7 is not None
    assert res7.counts.shape == (3, 1024)
    assert is_aswf7(p7)

    # --- v3 (ASWF single, 8192 канала, все counts < 100) ---
    counts_v3 = np.zeros((1, 8192), dtype=np.uint16)
    counts_v3[0] = 42
    sg_v3 = Spectrogram(
        counts=counts_v3,
        calibration=Calibration([1.0]),
        time_offsets_s=np.array([0.0]),
        real_time_s=np.array([1.0]),
        live_time_s=np.array([1.0]),
    )
    p3 = tmp_path / "v3.aswf"
    write_aswf(p3, sg_v3)

    res3 = load_spectrogram(str(p3))
    assert res3 is not None
    assert res3.counts.shape[1] == 8192
    assert not is_aswf7(p3)


# ---------------------------------------------------------------------------
# 7. Живая запись: close идемпотентен, второй writer — другой путь
# ---------------------------------------------------------------------------

def test_live_writer(tmp_path: Path):
    started_at = 1_700_000_000.0
    n_ch = 8192

    w = Aswf7LiveWriter(
        out_dir=tmp_path,
        started_at=started_at,
        channels=n_ch,
        baseline=None,
        calibration=[1.0],
    )
    # Три строки
    c1 = np.arange(n_ch, dtype=np.int64)
    c2 = np.arange(n_ch, dtype=np.int64) + 1
    c3 = np.arange(n_ch, dtype=np.int64) + 2
    w.write_row(c1, dur_sec=2.0, end_time=started_at + 2.0)
    w.write_row(c2, dur_sec=3.0, end_time=started_at + 5.0)
    w.write_row(c3, dur_sec=1.0, end_time=started_at + 6.0)

    # close дважды — не должно падать
    w.close()
    w.close()

    # строка без шкалы в начале не должна сбрасывать калибровку файла
    from awf._vendor.aswf import AswfWriter, Grid, Spectrum
    mixed = tmp_path / "mixed.aswf"
    with AswfWriter(mixed, 4, grids={1: Grid(4, [1.0, 2.0])}) as wr:
        wr.write(Spectrum([1, 2, 3, 4], duration_us=1_000_000))
        wr.write(Spectrum([1, 2, 3, 4], duration_us=1_000_000, grid=1))
    assert list(load_aswf7(mixed).calibration.coeffs) == [1.0, 2.0]

    loaded = load_aswf7(w.path)
    expected = np.stack([c1, c2, c3], axis=0)
    np.testing.assert_array_equal(loaded.counts, expected)
    np.testing.assert_array_equal(loaded.real_time_s, [2.0, 3.0, 1.0])

    # Второй writer с тем же started_at → другой путь
    w2 = Aswf7LiveWriter(
        out_dir=tmp_path,
        started_at=started_at,
        channels=n_ch,
        baseline=None,
        calibration=[1.0],
    )
    assert w2.path != w.path
    w2.close()


# ---------------------------------------------------------------------------
# 8. Оборванная запись: read с UserWarning, затем close
# ---------------------------------------------------------------------------

def test_live_aborted_read(tmp_path: Path):
    started_at = 1_700_000_000.0
    n_ch = 8192

    w = Aswf7LiveWriter(
        out_dir=tmp_path,
        started_at=started_at,
        channels=n_ch,
        baseline=None,
        calibration=[1.0],
    )
    # Две строки, close НЕ вызываем
    w.write_row(np.ones(n_ch, dtype=np.int64), dur_sec=1.0, end_time=started_at + 1.0)
    w.write_row(np.full(n_ch, 5, dtype=np.int64), dur_sec=1.0, end_time=started_at + 2.0)

    # Чтение без close → UserWarning
    with pytest.warns(UserWarning):
        loaded = load_aswf7(w.path)

    assert loaded.counts.shape[0] == 2
    np.testing.assert_array_equal(loaded.counts[0], np.ones(n_ch, dtype=np.int64))
    np.testing.assert_array_equal(loaded.counts[1], np.full(n_ch, 5, dtype=np.int64))

    # Дописываем и закрываем
    w.close()


@pytest.fixture
def web():
    """Локальный HTTP-сервер и opener с QtHttpsHandler."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import urllib.request
    from PySide6 import QtCore, QtWidgets

    app = QtCore.QCoreApplication.instance() or QtWidgets.QApplication([])

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/missing":
                self.send_error(404)
                return
            body = b"GET"
            self.send_response(200)
            self.send_header("X-Test", "1")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            resp = b"POST:" + body
            self.send_response(200)
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()

    from awf.io.https_qt import QtHttpsHandler

    class Over(QtHttpsHandler):
        handler_order = 100
        http_open = QtHttpsHandler.https_open

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), Over())
    yield opener, "http://127.0.0.1:%d" % server.server_address[1]
    server.shutdown()
    server.server_close()


def test_qt_handler_without_timeout(web):
    """GET без таймаута возвращает тело и заголовки."""
    opener, base = web
    with opener.open(base + "/ok") as r:
        assert r.read() == b"GET"
        assert r.headers["X-Test"] == "1"
        assert r.status == 200


def test_qt_handler_post_keeps_method_and_body(web):
    """POST сохраняет метод и тело запроса."""
    import urllib.request
    opener, base = web
    r = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
    # используем opener напрямую
    resp = opener.open(base + "/ok", data=b"a=1", timeout=5)
    assert resp.read() == b"POST:a=1"


def test_qt_handler_404_is_http_error(web):
    """404 превращается в urllib.error.HTTPError."""
    import urllib.error
    opener, base = web
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        opener.open(base + "/missing", timeout=5)
    assert exc_info.value.code == 404
