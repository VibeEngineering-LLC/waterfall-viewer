"""Отчёт целостности ASWF v7: CRC32 строк проверяется при чтении, статус честный (проверено N из M, ошибок K)."""

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import time
import warnings
from pathlib import Path

import numpy as np
import pytest

import awf.io.aswf7_io as io7
from awf.io.aswf7_io import Aswf7LiveWriter, load_aswf7, write_aswf7
from awf.model.spectrogram import Calibration, Spectrogram
from awf.ui.integrity_dialog import build_integrity_text

N_ROWS = 40
N_CH = 256


def _sg() -> Spectrogram:
    """Создаёт тестовую спектрограмму с фиксированным seed."""
    rng = np.random.default_rng(3)
    counts = rng.poisson(5.0, size=(N_ROWS, N_CH)).astype(np.int64)
    live = real = np.full(N_ROWS, 1.0)
    offsets = np.arange(N_ROWS, dtype=np.float64)
    cal = Calibration([0.0, 3.0])
    return Spectrogram(
        counts=counts,
        live_time_s=live,
        real_time_s=real,
        time_offsets_s=offsets,
        calibration=cal,
        t0_iso="2026-12-14T06:00:00Z",
    )


def _closed(tmp_path) -> Path:
    """Записывает закрытый v7-файл."""
    p = tmp_path / "closed.aswf"
    write_aswf7(p, _sg())
    return p


def _live(tmp_path) -> Path:
    """Записывает live v7-файл через Aswf7LiveWriter."""
    sg = _sg()
    w = Aswf7LiveWriter(tmp_path / "live", started_at=1_765_000_000.0, channels=N_CH)
    for i in range(N_ROWS):
        w.write_row([int(v) for v in sg.counts[i]], 1.0, 1_765_000_000.0 + i + 1)
    w.close()
    return w.path


def _damage_row(path: Path, k: int) -> None:
    """Повреждает байт в payload строки k (0-based)."""
    data = bytearray(path.read_bytes())
    positions = []
    start = 0
    while True:
        idx = data.find(b"ROW7", start)
        if idx == -1:
            break
        positions.append(idx)
        start = idx + 1
    pos = positions[k] + 44 + 3
    data[pos] ^= 0xFF
    path.write_bytes(bytes(data))


def _load(path, **kw):
    """Загрузка с подавлением предупреждений."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_aswf7(path, **kw)


@pytest.fixture(params=["closed", "live"])
def maker(request):
    """Параметризованный фикстура: закрытый или live файл."""
    fn = _closed if request.param == "closed" else _live
    return fn


def test_intact_file_reports_all_rows_checked(tmp_path, maker):
    """Целый файл: все строки проверены, текст OK."""
    p = maker(tmp_path)
    sg = _load(p)
    rep = sg.integrity_report
    assert rep["status"] == "ok"
    assert rep["checked"] == N_ROWS
    assert rep["total"] == N_ROWS
    assert rep["bad"] == 0
    assert rep["channels_in_file"] == N_CH
    text = build_integrity_text(sg.trimmed_channels(1))
    assert "CRC32: OK" in text
    assert f"из {N_ROWS}" in text
    assert "недоступен" not in text
    assert f"{N_CH}" in text


def test_damaged_row_reported_as_error(tmp_path, maker):
    """Повреждённая строка 26 (индекс 25): статус corrupt, загрузка останавливается."""
    p = maker(tmp_path)
    _damage_row(p, 25)
    if maker is _live:
        # live-файл: SDK сверяет строки хвоста с контрольной точкой уже при открытии — файл не открывается,
        # пользователь видит ошибку с номером строки (частичного показа SDK не даёт)
        with pytest.raises(ValueError, match=r"Строка 26 повреждена .*CRC32"):
            _load(p)
        return
    sg = _load(p)
    rep = sg.integrity_report
    assert rep["status"] == "corrupt"
    assert rep["bad"] == 1
    assert rep["bad_rows"] == [25]
    assert rep["checked"] == 25
    assert rep["total"] == N_ROWS
    assert sg.n_slices == 25
    assert np.array_equal(sg.counts.astype(np.int64), _sg().counts[:25])
    assert any("26" in n for n in sg.load_notes)
    text = build_integrity_text(sg)
    assert "ПОВРЕЖДЕНО" in text
    assert "CRC32: OK" not in text


def test_overview_reports_every_row_checked(tmp_path, maker, monkeypatch):
    """Режим overview: все строки проверены даже при укрупнении."""
    monkeypatch.setattr(io7, "OVERVIEW_CELLS", N_CH * 8)
    p = maker(tmp_path)
    sg = _load(p)
    assert getattr(sg, "row_block", 1) > 1
    assert sg.integrity_report["checked"] == N_ROWS == sg.integrity_report["total"]
    assert sg.integrity_report["status"] == "ok"
