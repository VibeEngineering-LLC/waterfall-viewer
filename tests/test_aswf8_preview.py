"""SDK 8, сохранность данных и предварительный просмотр ASWF."""
import struct
from threading import Event

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets

from awf._vendor.aswf import AswfReader, AswfWriter
from awf.io import aswf7_io as io
from awf.model.spectrogram import Calibration
from awf.ui import main_window as mw


@pytest.mark.parametrize("answer", ["No", "Yes", None])
def test_save_with_auto_extension(tmp_path, monkeypatch, answer):
    from types import SimpleNamespace

    source = recording(tmp_path / "source.aswf", n=4)
    sg = io.load_aswf7(source)
    target = tmp_path / "result.aswf"
    if answer:
        target.write_bytes(b"prior")
    prompts, saved = [], []
    buttons = QtWidgets.QMessageBox.StandardButton

    def confirm(parent, title, text, choices, default):
        prompts.append((text.splitlines()[-1], default))
        return buttons.Yes if answer == "Yes" else buttons.No

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", confirm)
    win = SimpleNamespace(_sg=sg, _sg_full=sg,
                          _overview_ctl=SimpleNamespace(after_save=saved.append),
                          statusBar=lambda: SimpleNamespace(showMessage=lambda *a: None))
    mw.MainWindow._do_save_as_aswf(win, str(tmp_path / "result"))
    assert prompts == ([(str(target), buttons.No)] if answer else [])
    assert target.read_bytes() == (b"prior" if answer == "No" else source.read_bytes())
    assert saved == ([] if answer == "No" else [sg])


def recording(path, major=8, append=False, n=600):
    factory = AswfWriter.create_append_only if append else AswfWriter
    with factory(path, 16, major=major, calibration=[0., 2.]) as writer:
        for i in range(n):
            writer.write([i + 1] * 15 + [99999], duration_us=1000000,
                         fields={12: struct.pack("<f", 1.25)} if major == 8 else {})
    return path


@pytest.mark.parametrize("major", [7, 8])
@pytest.mark.parametrize("append", [False, True])
def test_preview_and_recalibration(tmp_path, append, major):
    path = recording(tmp_path / "input.aswf", major, append)
    frames = []
    sg = mw.load_spectrogram(str(path), preview=lambda *args: frames.append(args))
    assert sg.integrity_report["version"] == f"{major}.{4 if append else 1}"
    assert sg.integrity_report["checked"] == 600
    assert np.array_equal(sg.counts[:, 0], np.arange(1, 601))
    assert (sg.counts[:, -1] == 99999).all()
    image, end, whole = frames[0]
    assert image.shape == (256, 15) and image[0, 0] == 1
    assert whole == (not append)
    if append:
        assert end == 256 and image[-1, 0] == 256
        assert frames[1][0][-1, 0] == 511
    else:
        assert end == 600 and image[-1, 0] == 600
    dest = tmp_path / "calibrated.aswf"
    sg.calibration = Calibration([0., 3.])
    io.save_aswf7(dest, sg)
    with AswfReader(dest) as r:
        assert r.major == major and r.verify() == 600
        assert r[599].calibration == (0., 3.)
        if major == 8:
            assert r[599].fields[12] == struct.pack("<f", 1.25)


@pytest.mark.parametrize("major", [7, 8])
def test_bad_row_outside_preview(tmp_path, major):
    from awf.ui.integrity_dialog import build_integrity_text

    path = recording(tmp_path / "bad.aswf", major)
    with AswfReader(path) as r:
        pos = r._offset(1) + 44
    raw = bytearray(path.read_bytes())
    raw[pos] ^= 1
    path.write_bytes(raw)
    frames = []
    with pytest.warns(UserWarning):
        result = io.load_aswf7(path, preview=lambda *args: frames.append(args))
    assert frames and result.source_incomplete
    assert result.integrity_report["bad_rows"] == [1]
    assert result.n_slices == 1
    report = result.integrity_report
    assert report["attempted"] == 257 and report["checked"] == 256
    assert report["bad_row_numbers"] == [2]
    text = build_integrity_text(result)
    assert "1 / 257 " in text and "Номера строк: 2" in text
    assert "1/257" in mw.MainWindow._integrity_suffix(report)
    assert any("Строка 2 " in note for note in result.load_notes)


def test_short_limited_and_changed(tmp_path):
    frames = []
    def show(*args):
        frames.append(args)
    io.load_aswf7(recording(tmp_path / "small.aswf", n=256), preview=show)
    path = recording(tmp_path / "long.aswf")
    io.load_aswf7(path, max_slices=8, preview=show)
    assert not frames
    def change(*_):
        with path.open("ab") as f:
            f.write(b"!")
    with pytest.raises(ValueError, match="изменился"):
        io.load_aswf7(path, preview=change)


def test_preview_cancel_and_switch(tmp_path, monkeypatch):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    a = recording(tmp_path / "first.aswf")
    b = recording(tmp_path / "second.aswf", n=4)
    gate = Event()
    digest = io._fingerprint
    def blocked(path, cancelled=None):
        if path == a:
            gate.wait(5)
        return digest(path, cancelled)
    monkeypatch.setattr(io, "_fingerprint", blocked)
    monkeypatch.setattr(mw.IntegrityDialog, "show_report", lambda *args: None)
    errors = []
    monkeypatch.setattr(mw.MainWindow, "_on_failed", lambda _, message: errors.append(message))
    monkeypatch.setattr(mw, "SETTINGS_APP", "WaterfallPreviewTest")
    win = mw.MainWindow()
    def until(condition):
        deadline = QtCore.QDeadlineTimer(5000)
        while not condition() and not deadline.hasExpired():
            app.processEvents(QtCore.QEventLoop.AllEvents, 10)
        assert condition(), errors
    try:
        win.open_file(str(a))
        until(lambda: win._preview is not None and win._preview.isVisible())
        assert not win._preview.image.pixmap().isNull()
        assert win._sg_full is None
        win._preview.reject()
        assert win._preview is None and win._loader is None
        win.open_file(str(b))
        gate.set()
        until(lambda: win._sg_full is not None)
        assert win._sg_full.source_path == str(b)
        assert not errors
    finally:
        gate.set()
        win.close()


@pytest.mark.parametrize("durations, expected", [
    ([1, 1, 1], [0, 1, 2]),
    ([1, 2, 4], [0, 1, 3]),
])
@pytest.mark.parametrize("major", [7, 8])
def test_consecutive_unknown_times(tmp_path, major, durations, expected):
    path = tmp_path / "times.aswf"
    with AswfWriter(path, 16, major=major, calibration=[0., 2.]) as w:
        for i, d in enumerate(durations):
            w.write([i] * 16, duration_us=d * 1_000_000,
                    **({"end_ticks": 101 * 10_000_000} if i == 0 else {}))
    assert io.load_aswf7(path).time_offsets_s.tolist() == expected


def test_missing_times_across_grids(tmp_path):
    from awf._vendor.aswf import Grid
    path = tmp_path / "times-grids.aswf"
    with AswfWriter(path, 16, major=8, grids={1: Grid(8, (0., 2.))}) as writer:
        for i, grid in enumerate([0, 1, 0, 1, 0]):
            writer.write([1] * (8 if grid else 16), duration_us=(i + 1) * 1_000_000,
                         grid=grid, **({"end_ticks": 101 * 10_000_000} if i == 0 else {}))
    assert io.load_aswf7(path).time_offsets_s.tolist() == [0, 3, 10]


def test_cancel_grid_load_and_close_range(tmp_path, monkeypatch):
    from awf.ui import overview_zoom as zoom
    from types import SimpleNamespace

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(mw, "SETTINGS_APP", "WaterfallGridCancelTest")
    started, stopped = Event(), Event()

    def blocked(*args, cancelled):
        started.set()
        for _ in range(500):
            if cancelled():
                stopped.set()
                raise InterruptedError
            QtCore.QThread.msleep(5)
        raise RuntimeError("timeout")

    def digest(path, cancelled=None):
        return blocked(cancelled=cancelled)

    path = recording(tmp_path / "select.aswf", n=4)
    monkeypatch.setattr(io, "_fingerprint", digest)
    monkeypatch.setattr(zoom, "load_aswf7_range", blocked)
    win = mw.MainWindow()
    try:
        win.open_file(str(path), grid_key=(16, (0., 2.)))
        assert started.wait(3) and not win._cancel_button.isHidden()
        assert win._preview is None
        win._cancel_button.click()
        assert stopped.wait(3) and win._cancel_button.isHidden()
        started.clear()
        stopped.clear()
        ctl = win._overview_ctl
        ctl.overview = win._sg = SimpleNamespace(calibration=None)
        ctl._start(0, 1)
        assert started.wait(3)
        worker = ctl._thread
        win.close()
        assert stopped.is_set() and not worker.isRunning()
        app.processEvents()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        assert not ctl.findChildren(zoom.RangeThread)
    finally:
        win.close()


def test_unfinished_v8_report(tmp_path):
    path = recording(tmp_path / "short.aswf", append=True, n=12)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.warns(UserWarning):
        sg = io.load_aswf7(path, preview=lambda *_: None)
    assert sg.source_incomplete and sg.integrity_report["status"] == "partial"
    assert "CRC32 OK" not in mw.MainWindow._integrity_suffix(sg.integrity_report)


def test_changed_or_missing_v8_source(tmp_path):
    path = recording(tmp_path / "original.aswf", n=8)
    sg = io.load_aswf7(path)
    path.rename(tmp_path / "moved.aswf")
    dest = tmp_path / "output.aswf"
    with pytest.raises(ValueError, match="изменён или удалён"):
        io.save_aswf7(dest, sg)
    recording(path, n=9)
    with pytest.raises(ValueError, match="изменён или удалён"):
        io.save_aswf7(dest, sg)
    assert not dest.exists()


def test_zoom_keeps_newest_request(monkeypatch):
    from types import SimpleNamespace
    from awf.ui import overview_zoom as zoom

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(mw, "SETTINGS_APP", "WaterfallRangeTest")
    win = mw.MainWindow()
    ctl = win._overview_ctl
    ctl.overview = win._sg = SimpleNamespace(calibration=None)
    target, shown = [(0, 1)], []
    started, resume = Event(), Event()

    def read(overview, lo, hi, **kwargs):
        if lo == 0:
            started.set()
            resume.wait(3)
        return SimpleNamespace(bounds=(lo, hi), calibration=None)

    monkeypatch.setattr(zoom, "load_aswf7_range", read)
    monkeypatch.setattr(ctl, "_current_range", lambda: target[0])
    monkeypatch.setattr(win, "_on_loaded", lambda sg, quiet: shown.append(sg))
    try:
        ctl._check_zoom()
        assert started.wait(3)
        target[0] = (4, 6)
        win._sg.calibration = Calibration([1., 3.])
        ctl._check_zoom()
        resume.set()
        deadline = QtCore.QDeadlineTimer(4000)
        while not shown and not deadline.hasExpired():
            app.processEvents(QtCore.QEventLoop.AllEvents, 10)
        assert [sg.bounds for sg in shown] == [(4, 6)]
        assert shown[0].calibration is ctl.overview.calibration is win._sg.calibration
    finally:
        resume.set()
        win.close()


@pytest.mark.parametrize("major", [7, 8])
@pytest.mark.parametrize("width", [8, 16])
def test_grid_selection_main_and_background(tmp_path, major, width):
    from types import SimpleNamespace
    from awf._vendor.aswf import Grid
    from awf.model.background import subtract_background

    path = tmp_path / "background.aswf"
    with AswfWriter(path, 16, major=major, calibration=[0., 2.],
                    grids={1: Grid(width, (0., 3.))}) as writer:
        writer.write([20] * 16, duration_us=1000000)
        writer.write([9] * width, duration_us=1000000, grid=1)
    main = mw.load_spectrogram(str(path))
    first, second = main.grid_options
    assert main.n_slices == 1 and main.counts[0, 0] == 20
    other = mw.load_spectrogram(str(path), grid_key=second)
    assert other.counts.shape == (1, width) and other.counts[0, 0] == 9
    assert list(other.calibration.coeffs) == [0., 3.]
    win = SimpleNamespace(_sg=main.trimmed_channels(1), _bg_raw=None)
    for key, expected in [(first, 0.), (second, 14.)]:
        win._choose_grid = lambda options: key
        cps = mw.MainWindow._compute_background(win, ("file", str(path)))
        result = subtract_background(win._sg, cps, win._bg_raw)
        assert result.counts[0, 0] == pytest.approx(expected)
    old = win._bg_raw = object()
    win._choose_grid = lambda options: None
    assert mw.MainWindow._compute_background(win, ("file", str(path))) is None
    assert win._bg_raw is old


@pytest.mark.parametrize("broken", ["crc", "tail"])
def test_bad_background_is_not_applied(tmp_path, broken):
    from types import SimpleNamespace
    src = recording(tmp_path / "bg.aswf", append=broken == "tail", n=4)
    data = bytearray(src.read_bytes())
    if broken == "crc":
        with AswfReader(src) as reader:
            data[reader._offset(1) + 44] ^= 1
    else:
        data = data[:-1]
    src.write_bytes(data)
    old = object()
    win = SimpleNamespace(_sg=object(), _bg_raw=old, _bg_cps=old)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="Файл фона"):
        mw.MainWindow._compute_background(win, ("file", str(src)))
    assert win._bg_raw is win._bg_cps is old


@pytest.mark.parametrize("suffix, title", [
    ("xml", "BecqMoni XML"), ("spe", "LSRM"), ("n42", "InterSpec/ANSI N42")
])
def test_export_filters(suffix, title):
    detect = mw.MainWindow._detect_export_fmt
    assert detect("out", f"{title} (*.{suffix})") == suffix
    assert detect("out." + suffix, "LSRM (*.spe)") == suffix


@pytest.mark.parametrize("gap", [False, True])
def test_export_ends_at_selected_slice(tmp_path, gap):
    from types import SimpleNamespace
    from awf._vendor.aswf import Grid

    path = tmp_path / "export.aswf"
    with AswfWriter(path, 16, major=8, grids={1: Grid(8, (0., 2.))}) as w:
        w.write([2] * 16, duration_us=1000000, end_ticks=1010000000)
        if gap:
            w.write([3] * 8, duration_us=2000000, grid=1)
        w.write([4] * 16, duration_us=3000000)
    sg = mw.load_spectrogram(str(path))
    result = {}
    win = SimpleNamespace(statusBar=lambda: SimpleNamespace(showMessage=lambda *args: None),
                          _write_spectrum=lambda *args, **kw: result.update(kw))
    win._export_interval_props = lambda *a: mw.MainWindow._export_interval_props(win, *a)
    mw.MainWindow._do_export_spectrum(win, "out.xml", "xml", (sg, (0, 1)))
    assert (result["end_time"] - result["mea_time"]).total_seconds() == 1


def test_grid_selection_preserves_other_scales(tmp_path, monkeypatch):
    from awf._vendor.aswf import Grid

    src = tmp_path / "mixed.aswf"
    with AswfWriter(src, 16, major=8, calibration=[0., 2.],
                    grids={1: Grid(8, (0., 2.)), 2: Grid(16, (0., 3.))}) as writer:
        for i, grid in enumerate([0, 1, 2, 0, 1]):
            writer.write([i + 1] * (8 if grid == 1 else 16), duration_us=1000000, grid=grid)
    sg = io.load_aswf7(src)
    assert len(sg.grid_options) == 3 and sg.integrity_report["checked"] == 5
    assert sg.time_offsets_s.tolist() == [0., 3.]
    original = src.read_bytes()
    sg.calibration = Calibration([0., 3.])
    with pytest.raises(ValueError, match="другой сеткой"):
        io.save_aswf7(src, sg)
    assert src.read_bytes() == original
    for scale in (4., 5.):
        sg.calibration = Calibration([0., scale])
        io.save_aswf7(src, sg)
        with AswfReader(src) as r:
            assert [row.calibration[1] for row in r] == [scale, 2., 3., scale, 2.]
    sg = io.load_aswf7(src, grid_key=(8, (0., 2.)))
    assert sg.counts[:, 0].tolist() == [2, 5]
    sg.calibration = Calibration([0., 4.])
    dest = tmp_path / "new.aswf"
    io.save_aswf7(dest, sg)
    with AswfReader(dest) as r:
        assert [row.calibration[1] for row in r] == [5., 4., 3., 5., 4.]
    monkeypatch.setattr(io, "OVERVIEW_CELLS", 16)
    overview = io.load_aswf7(src, grid_key=sg.grid_key)
    assert io.load_aswf7_range(overview, 0, 1).counts[:, 0].tolist() == [2, 5]


@pytest.mark.parametrize("major", [7, 8])
def test_limit_stops_before_bad_row(tmp_path, major):
    from awf.ui.integrity_dialog import build_integrity_text

    path = recording(tmp_path / "limited.aswf", major, n=600)
    with AswfReader(path) as reader:
        offset = reader._offset(500) + 44
    raw = bytearray(path.read_bytes())
    raw[offset] ^= 1
    path.write_bytes(raw)
    for limit in (3, 500):
        sg = io.load_aswf7(path, max_slices=limit)
        report = sg.integrity_report
        assert report["status"] == "partial" and sg.source_incomplete
        assert report["checked"] == sg.n_slices == limit
        assert report["total"] == 600
        assert "CRC32: OK" not in build_integrity_text(sg)
        assert "CRC32 OK" not in mw.MainWindow._integrity_suffix(report)
    with pytest.warns(UserWarning):
        full = io.load_aswf7(path)
    assert full.integrity_report["status"] == "corrupt"
    assert full.integrity_report["bad_rows"] == [500]


def test_limit_complete_and_filtered(tmp_path):
    from awf._vendor.aswf import Grid

    path = tmp_path / "filtered.aswf"
    with AswfWriter(path, 16, major=8, grids={1: Grid(8, (0., 2.))}) as writer:
        for grid in (0, 1, 0, 1):
            writer.write([1] * (8 if grid else 16), duration_us=1000000, grid=grid)
    for limit, checked, status in [(1, 2, "partial"), (2, 4, "ok"), (3, 4, "ok")]:
        sg = io.load_aswf7(path, max_slices=limit, grid_key=(8, (0., 2.)))
        assert sg.integrity_report["checked"] == checked
        assert sg.integrity_report["status"] == status
        assert sg.source_incomplete == (status == "partial")


def test_cancel_from_preview_skips_digest(tmp_path, monkeypatch):
    path = recording(tmp_path / "cancel.aswf")
    stop = Event()
    def unexpected(*args, **kwargs):
        pytest.fail("fingerprinting started after cancellation")
    monkeypatch.setattr(io, "_fingerprint", unexpected)
    with pytest.raises(InterruptedError):
        io.load_aswf7(path, preview=lambda *_: stop.set(), cancelled=stop.is_set)


def test_cancel_during_digest(tmp_path, monkeypatch):
    import hashlib
    from io import BytesIO

    data = bytes(range(256)) * 16384
    path = tmp_path / "digest.bin"
    path.write_bytes(data)
    expected = hashlib.sha256(data).hexdigest()
    assert io._fingerprint(path) == io._fingerprint(path, lambda: False) == expected
    stop = Event()
    reads = []
    class CancelOnRead(BytesIO):
        def read(self, size=-1):
            chunk = super().read(size)
            reads.append(len(chunk))
            stop.set()
            return chunk
    stream = CancelOnRead(data)
    monkeypatch.setattr(io, "open", lambda *_: stream, raising=False)
    with pytest.raises(InterruptedError):
        io._fingerprint(path, stop.is_set)
    assert stream.closed and len(reads) == 1 and 0 < reads[0] < len(data)


@pytest.mark.parametrize("major", [7, 8])
@pytest.mark.parametrize("append", [False, True])
def test_bad_first_row_is_not_empty(tmp_path, major, append):
    path = recording(tmp_path / "bad-first.aswf", major, append, n=4)
    raw = bytearray(path.read_bytes())
    raw[raw.index(f"ROW{major}".encode()) + 44] ^= 1
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="Строка 1 .*CRC32"):
        io.load_aswf7(path)


@pytest.mark.parametrize("major", [7, 8])
def test_append_only_crc_with_limit(tmp_path, major, monkeypatch):
    import os
    from awf.ui.integrity_dialog import build_integrity_text

    monkeypatch.setattr(os, "fsync", lambda fd: None)
    path = recording(tmp_path / "bad-live.aswf", major, True)
    raw = bytearray(path.read_bytes())
    pos = raw.index(f"ROW{major}".encode())
    for i in range(500):
        pos = raw.index(f"ROW{major}".encode(), pos + 1)
    assert struct.unpack_from("<Q", raw, pos + 8)[0] == 500
    raw[pos + 44] ^= 1
    path.write_bytes(raw)
    for limit in (None, 2):
        with pytest.warns(UserWarning):
            sg = io.load_aswf7(path, max_slices=limit)
        rep = sg.integrity_report
        assert rep["status"] == "corrupt" and rep["total"] is None
        assert rep["checked"] == 500 and rep["attempted"] == 501
        assert rep["bad_rows"] == [500] and rep["bad_row_numbers"] == [501]
        assert sg.n_slices == (limit or 500)
        assert f"показано: {sg.n_slices}." in sg.load_notes[0]
        assert "Строка 501" in sg.load_notes[0]
        assert "Номера строк: 501" in build_integrity_text(sg)


def test_save_keeps_neighbouring_tmp(tmp_path):
    src = recording(tmp_path / "source.aswf", n=4)
    dest = tmp_path / "copy.aswf"
    other = tmp_path / "copy.aswf.tmp"
    other.write_bytes(b"unrelated")
    sg = io.load_aswf7(src)
    io.save_aswf7(dest, sg)
    assert other.read_bytes() == b"unrelated" and dest.read_bytes() == src.read_bytes()
    sg.calibration = Calibration([1., 2.])
    io.save_aswf7(dest, sg)
    assert other.read_bytes() == b"unrelated"
    assert list(tmp_path.glob(".awf-*.tmp")) == []


@pytest.mark.parametrize("major", [7, 8])
@pytest.mark.parametrize("missing", [0, 1, 4, 5])
def test_append_preview_requires_complete_last_row(tmp_path, major, missing):
    path = recording(tmp_path / "tail.aswf", major, True, n=256)
    data = path.read_bytes()
    start = data.rindex(f"ROW{major}".encode())
    end = start + struct.unpack_from("<I", data, start + 4)[0]
    path.write_bytes(data[:end - missing])
    frames = []
    with pytest.warns(UserWarning):
        sg = io.load_aswf7(path, preview=lambda image, count, whole: frames.append(count))
    assert sg.integrity_report["status"] == "partial"
    assert sg.integrity_report["checked"] == (255 if missing else 256)
    assert frames == ([] if missing else [256])


@pytest.mark.parametrize("major", [7, 8])
def test_limited_append_counts_sdk_validation(tmp_path, major, monkeypatch):
    import os
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    path = recording(tmp_path / "append.aswf", major, True)
    original = AswfReader._decode
    verified = set()
    def trace(self, i, *args, **kwargs):
        row = original(self, i, *args, **kwargs)
        verified.add(i)
        return row
    monkeypatch.setattr(AswfReader, "_decode", trace)
    sg = io.load_aswf7(path, max_slices=2)
    assert sg.n_slices == 2 and sg.integrity_report["status"] == "partial"
    assert sg.integrity_report["checked"] == len(verified) == 600
    assert sg.integrity_report["attempted"] == 600


@pytest.mark.parametrize("major", [7, 8])
def test_index_checksum_is_not_row_error(tmp_path, major):
    from zlib import crc32
    path = recording(tmp_path / "index.aswf", major)
    raw = bytearray(path.read_bytes())
    raw[-16] ^= 1  # index_crc in END
    struct.pack_into("<I", raw, len(raw) - 4, crc32(raw[-40:-4]))
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="index CRC") as error:
        io.load_aswf7(path)
    assert "Строка" not in str(error.value)


@pytest.mark.parametrize("major", [7, 8])
def test_live_last_block_row_numbers(tmp_path, major, monkeypatch):
    import os
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    path = tmp_path / "live.aswf"
    with AswfWriter.create_live(path, 16, major=major, calibration=[0., 2.]) as writer:
        for i in range(600):
            writer.write([i] * 16, duration_us=1000000)
    data = path.read_bytes()
    magic = f"ROW{major}".encode()
    pos = 0
    for i in range(600):
        pos = data.index(magic, pos + 1)
        if i not in (511, 512, 599):
            continue
        assert struct.unpack_from("<Q", data, pos + 8)[0] == i
        damaged = bytearray(data)
        damaged[pos + 44] ^= 1
        path.write_bytes(damaged)
        if i == 511:
            with pytest.warns(UserWarning):
                sg = io.load_aswf7(path)
            assert sg.integrity_report["bad_row_numbers"] == [512]
        else:
            for limit in (None, 8):
                with pytest.raises(ValueError, match=f"Строка {i + 1} повреждена .*CRC32"):
                    io.load_aswf7(path, max_slices=limit)
    path.write_bytes(data)
    report = io.load_aswf7(path, max_slices=8).integrity_report
    assert report["checked"] == 96 and report["status"] == "partial"


@pytest.mark.parametrize("major", [7, 8])
@pytest.mark.parametrize("damaged", [(1, 599), (599,), (1,)])
def test_crc_counts_union_of_sample_and_main_pass(tmp_path, monkeypatch, major, damaged):
    from awf.ui.integrity_dialog import build_integrity_text

    path = recording(tmp_path / "union.aswf", major)
    raw = bytearray(path.read_bytes())
    with AswfReader(path) as reader:
        for i in damaged:
            raw[reader._offset(i) + 44] ^= 1
    path.write_bytes(raw)
    visited = set()
    original = AswfReader._decode
    def trace(self, index, *args, **kwargs):
        visited.add(index)
        return original(self, index, *args, **kwargs)
    monkeypatch.setattr(AswfReader, "_decode", trace)
    with pytest.warns(UserWarning):
        sg = io.load_aswf7(path, preview=lambda *_: None)
    rep = sg.integrity_report
    assert rep["bad_rows"] == list(damaged)
    assert rep["attempted"] == len(visited)
    assert rep["checked"] == len(visited.difference(damaged))
    assert rep["bad"] == len(damaged) and sg.n_slices == min(damaged)
    if len(damaged) == 2:
        assert len(visited) == 257
        assert "Номера строк: 2, 600" in build_integrity_text(sg)
        assert "2/257" in mw.MainWindow._integrity_suffix(rep)


@pytest.mark.parametrize("major", [7, 8])
@pytest.mark.parametrize("limit", [None, 8])
def test_cancel_in_recovery(tmp_path, monkeypatch, major, limit):
    import os
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    path = recording(tmp_path / "unfinished.aswf", major, True)
    path.write_bytes(path.read_bytes()[:-1])
    calls = []
    stop = Event()
    original = AswfReader._decode
    def trace(self, i, *args, **kwargs):
        row = original(self, i, *args, **kwargs)
        if i == 0 and calls:
            stop.set()
        calls.append(i)
        return row
    monkeypatch.setattr(AswfReader, "_decode", trace)
    with pytest.raises(InterruptedError):
        io.load_aswf7(path, max_slices=limit, preview=lambda *_: None, cancelled=stop.is_set)
    assert calls == list(range(600)) + [0]
    assert io._fingerprint(path)


def test_partial_status_count(tmp_path):
    path = recording(tmp_path / "limit.aswf")
    sg = io.load_aswf7(path, max_slices=3)
    assert "3/600" in mw.MainWindow._integrity_suffix(sg.integrity_report)


def test_save_uuid_collision_before_create(tmp_path, monkeypatch):
    from uuid import UUID
    src = recording(tmp_path / "source.aswf", n=4)
    sg = io.load_aswf7(src)
    fixed = UUID(int=42)
    monkeypatch.setattr(io, "uuid4", lambda: fixed)
    neighbour = tmp_path / f".awf-{fixed.hex}.tmp"
    neighbour.write_bytes(b"keep")
    destination = tmp_path / "existing.aswf"
    destination.write_bytes(b"previous")
    for coeffs, error in [([0., 2.], FileExistsError), ([1., 2.], FileExistsError),
                          ([float("nan"), 2.], ValueError)]:
        sg.calibration = Calibration(coeffs)
        with pytest.raises(error):
            io.save_aswf7(destination, sg)
        assert neighbour.read_bytes() == b"keep"
        assert destination.read_bytes() == b"previous"
