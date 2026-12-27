"""ASWF v7: маска 31 и поле истории BecqMoni (SDK c7d6653e)."""

import os
import struct
import warnings
from pathlib import Path

import numpy as np
import pytest

from awf._vendor.aswf import AswfWriter, Spectrum
from awf.io.aswf7_io import load_aswf7, save_aswf7
from awf.model.spectrogram import Calibration

N = 64
T0 = 17_970_000_000_000_000


def _row(i):
    return [(i * 7 + k) % 200 + 1 for k in range(N)]


def _truth(n):
    return np.array([_row(i) for i in range(n)])


def _write(w, a, b):
    for i in range(a, b):
        w.write(_row(i), duration_us=1_000_000, end_ticks=T0 + i * 10_000_000)


def _load(path):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_aswf7(path)


def _case(tmp_path, data):
    p = tmp_path / "case.aswf"
    p.write_bytes(data)
    return p


@pytest.fixture(scope="module")
def rec(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(os, "fsync", lambda fd: None)
    path = tmp_path_factory.mktemp("rec31") / "rec31.aswf"
    w = AswfWriter.create_append_only(path, N, calibration=[0.0, 3.0])
    _write(w, 0, 300)
    w.complete()
    closed_at = path.stat().st_size
    with AswfWriter.resume(path) as w:
        _write(w, 300, 560)
    mp.undo()
    return (path.read_bytes(), closed_at)


def test_mask31_signature(rec):
    data, _ = rec
    assert struct.unpack_from("<I", data, 16)[0] == 31


def test_mask31_first_session_opens(rec, tmp_path):
    data, closed_at = rec
    sg = _load(_case(tmp_path, data[:closed_at]))
    np.testing.assert_array_equal(sg.counts, _truth(300))
    assert sg.load_notes == []


def test_mask31_continued_after_reboot(rec, tmp_path):
    data, _ = rec
    sg = _load(_case(tmp_path, data))
    np.testing.assert_array_equal(sg.counts, _truth(560))
    assert sg.load_notes == []


def test_mask31_power_loss(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "fsync", lambda fd: None)
    path = tmp_path / "abort.aswf"
    w = AswfWriter.create_append_only(path, N, calibration=[0.0, 3.0])
    _write(w, 0, 300)
    w.abort()
    sg = _load(path)
    np.testing.assert_array_equal(sg.counts, _truth(300))
    joined = " ".join(sg.load_notes)
    assert "Подтверждено строк: 256, показано: 300" in joined
    assert "оборван" in joined
    assert "повреждён внутри" not in joined


def test_mask31_damage_in_the_middle(rec, tmp_path):
    data, _ = rec
    p = data.find(b"ROW7")
    while p != -1 and struct.unpack_from("<Q", data, p + 8)[0] != 400:
        p = data.find(b"ROW7", p + 1)
    assert p != -1
    buf = bytearray(data)
    buf[p + 50] ^= 0x5A
    sg = _load(_case(tmp_path, bytes(buf)))
    np.testing.assert_array_equal(sg.counts, _truth(400))
    joined = " ".join(sg.load_notes)
    assert "повреждён внутри" in joined
    assert "показано: 400" in joined


def test_mask31_never_shows_wrong_counts(rec, tmp_path):
    data, _ = rec
    loaded = 0
    for c in range(0, len(data), 331):
        try:
            sg = _load(_case(tmp_path, data[:c]))
        except Exception:
            continue
        n = sg.counts.shape[0]
        assert n <= 560
        assert np.array_equal(sg.counts, _truth(n))
        loaded += 1
    for off in range(0, len(data), 353):
        buf = bytearray(data)
        buf[off] ^= 0x5A
        try:
            sg = _load(_case(tmp_path, bytes(buf)))
        except Exception:
            continue
        n = sg.counts.shape[0]
        assert n <= 560
        assert np.array_equal(sg.counts, _truth(n))
        if n < 560:
            assert len(sg.load_notes) > 0
        loaded += 1
    assert loaded >= 20


def test_mask31_rescale_save(rec, tmp_path):
    data, _ = rec
    src = _case(tmp_path, data)
    before = src.read_bytes()
    sg = _load(src)
    sg.calibration = Calibration([1.0, 2.0])
    out = tmp_path / "out.aswf"
    save_aswf7(out, sg)
    sg2 = _load(out)
    np.testing.assert_array_equal(sg2.counts, _truth(560))
    assert list(sg2.calibration.coeffs) == [1.0, 2.0]
    assert src.read_bytes() == before


def test_becqmoni_history_sensors(tmp_path):
    meta = {"kind": "export", "source": "native",
            "fields": {"16384": "org.becqmoni.aswf6.clock_sensors.v1"}}
    path = tmp_path / "hist.aswf"
    w = AswfWriter.create_live(path, N, calibration=[0.0, 3.0], metadata=meta)
    w.write(Spectrum(counts=_row(0), duration_us=1_000_000,
                     fields={16384: struct.pack("<I4f", 1_790_000_000, 10.5, 20.25, 0.125, 21.5)}))
    w.complete()
    sg = _load(path)
    np.testing.assert_allclose(sg.dose_rate_usv_h, [0.125])
    np.testing.assert_allclose(sg.temperature_c, [21.5])
    np.testing.assert_allclose(sg.gps_track, [[10.5, 20.25]])


def test_foreign_private_field_is_not_sensors(tmp_path):
    meta = {"kind": "export", "source": "native",
            "fields": {"16384": "org.example.other.v1"}}
    path = tmp_path / "hist.aswf"
    w = AswfWriter.create_live(path, N, calibration=[0.0, 3.0], metadata=meta)
    w.write(Spectrum(counts=_row(0), duration_us=1_000_000,
                     fields={16384: struct.pack("<I4f", 1_790_000_000, 10.5, 20.25, 0.125, 21.5)}))
    w.complete()
    sg = _load(path)
    assert sg.dose_rate_usv_h is None
    assert sg.temperature_c is None
    assert sg.gps_track is None
