"""Регрессии: смена файла под модальным окном; перезапись старых .aswf; живое время."""

import struct
import numpy as np
import pytest
from PySide6 import QtWidgets
import awf.ui.main_window as mw
from awf._vendor.aswf import AswfReader, AswfWriter, Grid
from awf.io.aswf7_io import load_aswf7, save_aswf7, write_aswf7
from awf.io.aswf_loader import load_aswf
from awf.io.aswf_single_writer import write_aswf
from awf.model.spectrogram import Calibration, Spectrogram
from awf.ui.device_data_panel import build_device_csv
from test_aswf_v6 import _build_v6, _rows


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def boxes(monkeypatch):
    calls = []

    def _make(name):
        def fake(*args, **kw):
            calls.append((name, args))
            return QtWidgets.QMessageBox.Ok
        return fake

    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", _make("warning"))
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", _make("critical"))
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", _make("information"))
    return calls


def _v7(path, value, calibration=(0.0, 1.0), two_scales=False):
    with AswfWriter(path, 8, calibration=list(calibration), metadata={}, baseline=[0] * 8,
                    grids={1: Grid(8, [0.0, 3.0])}) as w:
        w.write([value] * 8, duration_us=value * 1_000_000, grid=0)
        w.write([value] * 8, duration_us=value * 1_000_000, grid=1 if two_scales else 0)
    return path


def _loader_of_b(window, b_path):
    used = [False]

    def switch():
        if not used[0]:
            used[0] = True
            window._on_loaded(load_aswf7(str(b_path)))

    return switch


def _opened(tmp_path):
    a = _v7(tmp_path / "a.aswf", 1)
    b = _v7(tmp_path / "b.aswf", 7, calibration=(0.0, 2.0))
    w = mw.MainWindow()
    w._on_loaded(load_aswf7(str(a)))
    return w, a, b


def _counts_on_disk(path):
    with AswfReader(str(path)) as r:
        return [list(row.counts) for row in r.read_all()]


def _legacy(path, rows):
    sg = Spectrogram(
        counts=np.full((rows, 8192), 3, dtype=np.uint16),
        calibration=Calibration([1.0, 1.0]),
        time_offsets_s=np.arange(rows, dtype=float),
        real_time_s=np.ones(rows),
        live_time_s=np.ones(rows),
    )
    write_aswf(str(path), sg)


# --- Дефект 1: смена файла под модальным окном ---


def test_load_during_notes_warning(app, tmp_path, monkeypatch):
    a = _v7(tmp_path / "a.aswf", 1, two_scales=True)
    b = _v7(tmp_path / "b.aswf", 7)
    w = mw.MainWindow()
    switch = _loader_of_b(w, b)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args, **kw: switch())
    with pytest.warns(UserWarning):
        w._on_loaded(load_aswf7(str(a)))
    assert w._sg.source_path == str(b)
    assert w._sg_full.source_path == str(b)
    assert int(w._sg.counts[0, 0]) == 7
    assert int(w._sg_full.counts[0, 0]) == 7


def test_save_dialog_switch_saves_file_that_was_on_screen(app, tmp_path, monkeypatch, boxes):
    w, a, b = _opened(tmp_path)
    switch = _loader_of_b(w, b)

    def fake(*args, **kw):
        switch()
        return str(a), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", fake)
    w._save_as_aswf()
    assert _counts_on_disk(a) == [[1] * 8, [1] * 8]


def test_export_dialog_switch(app, tmp_path, monkeypatch, boxes):
    w, a, b = _opened(tmp_path)
    switch = _loader_of_b(w, b)

    def fake(*args, **kw):
        switch()
        return str(tmp_path / "out.n42"), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", fake)
    got = []
    monkeypatch.setattr(w, "_write_spectrum", lambda path, fmt, spec, *args, **kw: got.append(list(map(int, spec))))
    w._export_spectrum()
    assert got == [[2] * 7]


def test_calibration_dialog_switch(app, tmp_path, monkeypatch, boxes):
    w, a, b = _opened(tmp_path)
    switch = _loader_of_b(w, b)

    class FakeSignal:
        def connect(self, fn):
            self.fn = fn

    class FakeDialog:
        def __init__(self, *args, **kw):
            self.calibrationApplied = FakeSignal()

        def exec(self):
            switch()
            self.calibrationApplied.fn([5.0, 3.0])
            return 0

    monkeypatch.setattr(mw, "CalibrationDialog", FakeDialog)
    w._open_calibration_dialog()
    assert list(w._sg.calibration.coeffs) == [0.0, 2.0]
    assert [c[0] for c in boxes] == ["warning"]


def test_background_dialog_switch(app, tmp_path, monkeypatch, boxes):
    w, a, b = _opened(tmp_path)
    switch = _loader_of_b(w, b)

    class FakeDialog:
        def __init__(self, *args, **kw):
            pass

        def exec(self):
            switch()
            return QtWidgets.QDialog.Accepted

        def result_spec(self):
            return ("range", 0, 1)

    monkeypatch.setattr(mw, "BackgroundDialog", FakeDialog)
    w._on_bg_select()
    assert w._bg_cps is None
    assert [c[0] for c in boxes] == ["warning"]


def test_device_csv_dialog_switch(app, tmp_path, monkeypatch, boxes):
    w, a, b = _opened(tmp_path)
    switch = _loader_of_b(w, b)
    expected = build_device_csv(w._sg)
    out = tmp_path / "d.csv"

    def fake(*args, **kw):
        switch()
        return str(out), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", fake)
    w._device_data._export_csv()
    assert out.read_text(encoding="utf-8") == expected


# --- Дефект 2: старый .aswf изменён после открытия ---


def test_legacy_changed_after_open_not_overwritten(app, tmp_path, boxes):
    src = tmp_path / "s.aswf"
    _legacy(src, 2)
    w = mw.MainWindow()
    w._on_loaded(load_aswf(str(src)))
    _legacy(src, 5)
    before = src.read_bytes()
    w._do_save_as_aswf(str(src))
    assert src.read_bytes() == before
    assert [c[0] for c in boxes] == ["critical"]
    other = tmp_path / "other.aswf"
    w._do_save_as_aswf(str(other))
    assert load_aswf7(str(other)).n_slices == 2


# --- Дефект 3: повреждённый старый файл ---


def test_legacy_corrupt_row_not_overwritten(tmp_path):
    src = tmp_path / "v6.aswf"
    _build_v6(src, _rows(3))
    raw = bytearray(src.read_bytes())
    raw[raw.index(struct.pack("<H", 20))] = 0x99
    src.write_bytes(bytes(raw))
    sg = load_aswf(str(src))
    assert sg.integrity_report["status"] == "corrupt"
    before = src.read_bytes()
    with pytest.raises(ValueError):
        save_aswf7(src, sg)
    assert src.read_bytes() == before
    other = tmp_path / "other.aswf"
    save_aswf7(other, sg)
    assert other.exists()
    assert src.read_bytes() == before


def test_legacy_bad_header_crc_not_overwritten(tmp_path):
    src = tmp_path / "v6.aswf"
    _build_v6(src, _rows(3))
    raw = src.read_bytes()
    assert b"1790000000" in raw
    if b'"saved_at":0' in raw:
        changed = raw.replace(b'"saved_at":0', b'"saved_at":1', 1)
    else:
        changed = raw.replace(b'"saved_at": 0', b'"saved_at": 1', 1)
    assert changed != raw
    src.write_bytes(changed)
    with pytest.warns(UserWarning):
        sg = load_aswf(str(src))
    before = src.read_bytes()
    with pytest.raises(ValueError):
        save_aswf7(src, sg)
    assert src.read_bytes() == before


def test_legacy_intact_over_self_still_allowed(tmp_path):
    src = tmp_path / "v6.aswf"
    _build_v6(src, _rows(3))
    sg = load_aswf(str(src))
    assert sg.integrity_report["status"] == "ok"
    save_aswf7(src, sg)
    assert load_aswf7(str(src)).n_slices == 3


# --- Дефект 4: живое время ---


@pytest.mark.parametrize("live, expected", [
    (np.array([np.nan, np.nan]), [0.0, 0.0]),
    (np.array([8.0, 0.0]), [8.0, 0.0]),
])
def test_live_time_is_not_replaced_by_real(tmp_path, live, expected):
    sg = Spectrogram(
        counts=np.ones((2, 4), dtype=np.uint16),
        calibration=Calibration([0.0, 1.0]),
        time_offsets_s=np.array([0.0, 10.0]),
        real_time_s=np.array([10.0, 10.0]),
        live_time_s=live,
    )
    p = tmp_path / "s.aswf"
    write_aswf7(p, sg)
    with AswfReader(str(p)) as r:
        assert [row.duration_us / 1e6 for row in r.read_all()] == expected
    out = load_aswf7(str(p))
    assert list(out.live_time_s) == expected
    assert list(out.real_time_s) == [10.0, 10.0]
