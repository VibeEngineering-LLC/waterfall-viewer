import struct
import json
import zlib
import warnings
from datetime import datetime, timezone
import numpy as np
import pytest
from awf.io.aswf_loader import load_aswf

CH = 16


def _rows(n):
    return [[(i + 1) * 10] + [1] * (CH - 1) for i in range(n)]


def _build_v6(path, rows, *, rec_sessions=None, row_seqs=None, flags=None,
              timestamps=None, durations=None, kind="segment", trailer=True,
              trailer_rows=None, channels=16, seg_seq=5) -> str:
    CH = channels
    off_spect = 0
    off_dur = CH * 2
    off_ts = off_dur + 2
    off_lat = off_ts + 4
    off_lon = off_lat + 4
    off_dose = off_lon + 4
    off_temp = off_dose + 4
    off_rec = off_temp + 4
    off_seq = off_rec + 4
    off_flags = off_seq + 4
    off_sat_ch = off_flags + 2
    off_sat_lost = off_sat_ch + 2
    off_crc = off_sat_lost + 4
    S = off_crc + 4
    crc_off = off_crc

    row_bytes = b""
    for i, row in enumerate(rows):
        rec_session = rec_sessions[i] if rec_sessions is not None else 7
        row_seq = row_seqs[i] if row_seqs is not None else i
        flag = flags[i] if flags is not None else (32 if i == 0 else 0)
        duration = durations[i] if durations is not None else 60
        timestamp = timestamps[i] if timestamps is not None else 1790000000 + 60 * (i + 1)
        buf = struct.pack(f"<{CH}H", *row)
        buf += struct.pack("<H", duration)
        buf += struct.pack("<I", timestamp)
        buf += struct.pack("<f", float("nan"))
        buf += struct.pack("<f", float("nan"))
        buf += struct.pack("<f", float("nan"))
        buf += struct.pack("<f", float("nan"))
        buf += struct.pack("<I", rec_session)
        buf += struct.pack("<I", row_seq)
        buf += struct.pack("<H", flag)
        buf += struct.pack("<H", 0)
        buf += struct.pack("<I", 0)
        crc = zlib.crc32(buf) & 0xFFFFFFFF
        buf += struct.pack("<I", crc)
        row_bytes += buf

    hdr = {}
    hdr["saved_rows"] = 0
    hdr["saved_at"] = 0
    hdr["format"] = "atomspectra-waterfall"
    hdr["version"] = 6
    hdr["channels"] = CH
    hdr["dtype"] = "uint16"
    hdr["byte_order"] = "little"
    hdr["row_stride"] = S
    hdr["row_fields"] = [
        {"name": "spectrum", "dtype": "uint16", "offset": off_spect, "channels": CH},
        {"name": "duration", "dtype": "uint16", "offset": off_dur},
        {"name": "timestamp", "dtype": "uint32", "offset": off_ts, "meaning": "row_end"},
        {"name": "latitude", "dtype": "float32", "offset": off_lat},
        {"name": "longitude", "dtype": "float32", "offset": off_lon},
        {"name": "dose_rate", "dtype": "float32", "offset": off_dose},
        {"name": "temperature", "dtype": "float32", "offset": off_temp},
        {"name": "rec_session", "dtype": "uint32", "offset": off_rec},
        {"name": "row_seq", "dtype": "uint32", "offset": off_seq},
        {"name": "row_flags", "dtype": "uint16", "offset": off_flags},
        {"name": "sat_ch", "dtype": "uint16", "offset": off_sat_ch},
        {"name": "sat_lost", "dtype": "uint32", "offset": off_sat_lost},
        {"name": "crc32", "dtype": "uint32", "offset": off_crc, "covers": crc_off},
    ]
    hdr["baseline"] = {"dtype": "uint32", "channels": CH, "byte_order": "little"}
    hdr["compressed"] = False
    if kind == "segment":
        hdr["seg_seq"] = seg_seq
    hdr["interval_sec"] = 60
    hdr["started_at"] = 1790000000
    hdr["calibration"] = [0.0, 3.0, 0.0]
    hdr["kind"] = kind
    if kind != "stitched":
        hdr["rec_session"] = rec_sessions[0] if rec_sessions is not None else 7
    hdr["sat_policy"] = "clip"

    hlen = 4096
    body = json.dumps(hdr, separators=(",", ":")).encode()
    head = body[:-1]
    c = zlib.crc32(b"ASWF" + struct.pack("<I", hlen) + head) & 0xFFFFFFFF
    json_bytes = head + b',"hdr_crc32":' + str(c).encode() + b"}"
    if len(json_bytes) < hlen:
        json_bytes += b" " * (hlen - len(json_bytes))

    baseline = b"\x00" * (CH * 4)

    trailer_bytes = b""
    if trailer:
        n_rows = trailer_rows if trailer_rows is not None else len(rows)
        first_seq = row_seqs[0] if row_seqs is not None else 0
        last_seq = row_seqs[-1] if row_seqs is not None else len(rows) - 1
        t_seg_seq = seg_seq if kind == "segment" else 0
        t_rec_session = (rec_sessions[0] if rec_sessions is not None else 7) if kind != "stitched" else 0
        t = struct.pack("<4sHHIIIIII4sIIIII4s",
                        b"ASWT", 1, 64, n_rows, first_seq, last_seq,
                        t_seg_seq, t_rec_session, c,
                        b"\x00" * 4, 0, 0, 0, 0, 0,
                        b"\x00" * 4)
        t_crc = zlib.crc32(t) & 0xFFFFFFFF
        trailer_bytes = t + struct.pack("<I", t_crc)

    data = b"ASWF" + struct.pack("<I", hlen) + json_bytes + baseline + row_bytes + trailer_bytes
    path.write_bytes(data)
    return str(path)


def test_v6_treiler_bez_preduprezhdeniya(tmp_path):
    p = _build_v6(tmp_path / "сегмент 1.aswf", _rows(3))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = load_aswf(p)
    for warning in w:
        assert "неполного" not in str(warning.message), "Не должно быть предупреждения о неполном треилере"
    assert result.counts.shape == (3, CH), f"Ожидалась форма (3, {CH}), получена {result.counts.shape}"
    assert result.integrity_report["trailer"] == "valid", "Трейлер должен быть валиден"
    assert result.integrity_report["hdr_crc_ok"] is True, "hdr_crc32 должен совпадать"
    assert result.integrity_report["status"] == "ok", "Статус должен быть ok"


def test_v6_bityi_treiler_preduprezhdaet(tmp_path):
    p = _build_v6(tmp_path / "сегмент 2.aswf", _rows(3), trailer_rows=99)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = load_aswf(p)
    found = any("неполного" in str(warning.message) for warning in w)
    assert found, "Ожидалось предупреждение о неполном треилере"
    assert result.integrity_report["trailer"] == "invalid", "Трейлер должен быть невалиден"
    assert result.counts.shape[0] == 3, "Должно остаться 3 строки"


def test_v6_bitaya_shapka(tmp_path):
    p = _build_v6(tmp_path / "сегмент 3.aswf", _rows(2))
    data = (tmp_path / "сегмент 3.aswf").read_bytes()
    data = data.replace(b"3.0", b"4.0", 1)
    (tmp_path / "сегмент 3.aswf").write_bytes(data)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = load_aswf(str(tmp_path / "сегмент 3.aswf"))
    found = any("hdr_crc32" in str(warning.message) for warning in w)
    assert found, "Ожидалось предупреждение о несовпадении hdr_crc32"
    assert result.integrity_report["hdr_crc_ok"] is False, "hdr_crc32 не должен совпадать"


def test_skleika_starym_priemnikom(tmp_path):
    rows = _rows(70)
    rec_sessions = [7] * 40 + [9] * 30
    row_seqs = list(range(40)) + list(range(30))
    flags = [0] * 70
    flags[0] = 32
    flags[40] = 32
    p = _build_v6(tmp_path / "сегмент 4.aswf", rows,
                  rec_sessions=rec_sessions, row_seqs=row_seqs, flags=flags,
                  trailer=False)
    result = load_aswf(p)
    assert result.integrity_report["stitched_legacy"] is True, "Должна быть определена склейка старым приёмником"
    assert 40 in result.integrity_report["joints"], f"Стык на позиции 40 не найден: {result.integrity_report['joints']}"


def test_ne_skleika_obychnyi_segment(tmp_path):
    p = _build_v6(tmp_path / "сегмент 5.aswf", _rows(3))
    result = load_aswf(p)
    assert result.integrity_report["stitched_legacy"] is False, "Обычный сегмент не является склейкой"
    assert result.integrity_report["joints"] == [], f"Стыков не ожидается: {result.integrity_report['joints']}"


def test_poteri_po_row_seq_a_ne_po_vremeni(tmp_path):
    rows = _rows(4)
    row_seqs = [0, 1, 5, 6]
    timestamps = [1790000060 + 60 * i for i in range(4)]
    p = _build_v6(tmp_path / "сегмент 6.aswf", rows, row_seqs=row_seqs, timestamps=timestamps)
    result = load_aswf(p)
    entry = None
    for gap in (result.time_gaps or []):
        if gap.get("by") == "row_seq":
            entry = gap
            break
    assert entry is not None, "Не найдено пропуск по row_seq в time_gaps"
    assert entry["after_slice"] == 1, f"after_slice должен быть 1, получено {entry['after_slice']}"
    assert entry["missing_rows"] == 3, f"missing_rows должен быть 3, получено {entry['missing_rows']}"
    assert entry["by"] == "row_seq", "by должно быть row_seq"
    assert result.integrity_report["rows_lost_by_row_seq"] == 3, "rows_lost_by_row_seq должен быть 3"


def test_baza_vremeni_pervaya_stroka_bez_bita6(tmp_path):
    rows = _rows(4)
    flags = [32 | 64, 64, 0, 0]
    timestamps = [0, 0, 1790000180, 1790000240]
    durations = [60, 60, 60, 60]
    p = _build_v6(tmp_path / "сегмент 7.aswf", rows, flags=flags, timestamps=timestamps, durations=durations)
    result = load_aswf(p)
    expected_t0 = 1790000180 - 60
    expected_iso = datetime.fromtimestamp(expected_t0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert result.t0_iso == expected_iso, f"t0_iso: ожидалось {expected_iso}, получено {result.t0_iso}"
    assert result.time_offsets_s[2] == pytest.approx(0.0), "time_offsets_s[2] должен быть 0.0"
    assert result.time_offsets_s[3] == pytest.approx(60.0), "time_offsets_s[3] должен быть 60.0"


def test_chasy_perestavleny(tmp_path):
    rows = _rows(3)
    flags = [32, 0, 0]
    timestamps = [1790000060, 1790000120, 1790000100]
    p = _build_v6(tmp_path / "сегмент 8.aswf", rows, flags=flags, timestamps=timestamps)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = load_aswf(p)
    found = any("часы переставлены" in str(warning.message) for warning in w)
    assert found, "Ожидалось предупреждение о перестановке часов"
    assert result.integrity_report["clock_back"] == 1, f"clock_back должен быть 1, получено {result.integrity_report['clock_back']}"


def test_v5_bez_izmenenii(tmp_path):
    CH_local = 16
    S = CH_local * 2 + 2 + 4 + 4
    off_spect = 0
    off_dur = CH_local * 2
    off_ts = off_dur + 2
    off_crc = off_ts + 4
    crc_off = off_crc

    row_bytes = b""
    for i in range(2):
        row_data = [(i + 1) * 10 if j == 0 else 1 for j in range(CH_local)]
        buf = struct.pack(f"<{CH_local}H", *row_data)
        buf += struct.pack("<H", 60)
        buf += struct.pack("<I", 1790000000 + 60 * (i + 1))
        crc = zlib.crc32(buf) & 0xFFFFFFFF
        buf += struct.pack("<I", crc)
        row_bytes += buf

    hdr = {}
    hdr["saved_rows"] = 0
    hdr["saved_at"] = 0
    hdr["format"] = "atomspectra-waterfall"
    hdr["version"] = 5
    hdr["channels"] = CH_local
    hdr["dtype"] = "uint16"
    hdr["byte_order"] = "little"
    hdr["row_stride"] = S
    hdr["row_fields"] = [
        {"name": "spectrum", "dtype": "uint16", "offset": off_spect, "channels": CH_local},
        {"name": "duration", "dtype": "uint16", "offset": off_dur},
        {"name": "timestamp", "dtype": "uint32", "offset": off_ts},
        {"name": "crc32", "dtype": "uint32", "offset": off_crc, "covers": crc_off},
    ]
    hdr["compressed"] = False
    hdr["interval_sec"] = 60
    hdr["started_at"] = 1790000000

    hlen = 4096
    body = json.dumps(hdr, separators=(",", ":")).encode()
    head = body[:-1]
    c = zlib.crc32(b"ASWF" + struct.pack("<I", hlen) + head) & 0xFFFFFFFF
    json_bytes = head + b',"hdr_crc32":' + str(c).encode() + b"}"
    if len(json_bytes) < hlen:
        json_bytes += b" " * (hlen - len(json_bytes))

    path = tmp_path / "сегмент 9.aswf"
    data = b"ASWF" + struct.pack("<I", hlen) + json_bytes + row_bytes
    path.write_bytes(data)

    result = load_aswf(str(path))
    assert "trailer" not in result.integrity_report, "В v5 не должно быть ключа trailer"
    assert result.counts.shape == (2, CH), f"Ожидалась форма (2, {CH}), получена {result.counts.shape}"


# ---------------------------------------------------------------------------
# Дополнительные тесты: убийство выживших мутантов загрузчика (2026-12-12).
# Каждый тест целится ровно в один признак; соседние признаки держатся «чистыми».
# ---------------------------------------------------------------------------

def _patch_trailer(path, offset, raw):
    """Перезаписывает байты внутри 64-байтного трейлера и пересчитывает его CRC (последние 4 байта)."""
    import pathlib
    p = pathlib.Path(path)
    data = bytearray(p.read_bytes())
    base = len(data) - 64
    data[base + offset:base + offset + len(raw)] = raw
    crc = zlib.crc32(bytes(data[base:base + 60])) & 0xFFFFFFFF
    data[base + 60:base + 64] = struct.pack("<I", crc)
    p.write_bytes(bytes(data))


def test_v6_treiler_pomoshnik_ne_lomaet_valid(tmp_path):
    # Контроль помощника: перезапись теми же байтами + пересчёт CRC не ломает трейлер.
    p = _build_v6(tmp_path / "т0.aswf", _rows(3))
    _patch_trailer(p, 0, b"ASWT")
    assert load_aswf(p).integrity_report["trailer"] == "valid"


@pytest.mark.parametrize("name, offset, raw", [
    ("magic", 0, b"ASWX"),                      # мутант 2: magic
    ("tver", 4, struct.pack("<H", 2)),
    ("tlen", 6, struct.pack("<H", 65)),
])
def test_v6_treiler_nevernyi_zagolovok_invalid(tmp_path, name, offset, raw):
    p = _build_v6(tmp_path / f"т_{name}.aswf", _rows(3))
    _patch_trailer(p, offset, raw)   # остальные поля верны, CRC трейлера пересчитан
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = load_aswf(p)
    assert result.integrity_report["trailer"] == "invalid", f"Трейлер с чужим {name} должен быть invalid"


_SEAM_SESSIONS = [7, 7, 7, 9, 9, 9]
_SEAM_SEQ = [0, 1, 2, 3, 4, 5]


def test_shov_tolko_po_rec_session(tmp_path):
    # мутант 5: смена rec_session при непрерывном row_seq и без флагов шва
    p = _build_v6(tmp_path / "шов_сессия.aswf", _rows(6), rec_sessions=_SEAM_SESSIONS,
                  row_seqs=_SEAM_SEQ, flags=[32, 0, 0, 0, 0, 0], trailer=False)
    rep = load_aswf(p).integrity_report
    assert rep["joints"] == [3], f"Шов только по rec_session должен быть на позиции 3: {rep['joints']}"


@pytest.mark.parametrize("bit", [4, 5, 7])
def test_shov_tolko_po_bitu_flagov(tmp_path, bit):
    # мутант 6: ровно один бит row_flags (4, 5 или 7) при той же rec_session и непрерывном row_seq
    flags = [32, 0, 0, 1 << bit, 0, 0]
    p = _build_v6(tmp_path / f"шов_бит{bit}.aswf", _rows(6), rec_sessions=[7] * 6,
                  row_seqs=_SEAM_SEQ, flags=flags, trailer=False)
    rep = load_aswf(p).integrity_report
    assert rep["joints"] == [3], f"Бит {bit} должен давать шов на позиции 3: {rep['joints']}"


def test_net_shva_bez_priznakov(tmp_path):
    # контр-кейс: та же сессия, непрерывный row_seq, бит 6 (не шов) и ни одного из битов 4/5/7
    p = _build_v6(tmp_path / "без_шва.aswf", _rows(6), rec_sessions=[7] * 6,
                  row_seqs=_SEAM_SEQ, flags=[32, 0, 0, 64, 0, 0], trailer=False)
    rep = load_aswf(p).integrity_report
    assert rep["joints"] == [], f"Шва быть не должно: {rep['joints']}"
    assert rep["stitched_legacy"] is False


def test_propusk_rovno_odnoi_stroki_row_seq(tmp_path):
    # мутант 7: row_seq [0,1,3,4] — потеряна ровно одна строка (sq[i] == sq[i-1] + 2)
    p = _build_v6(tmp_path / "пропуск1.aswf", _rows(4), row_seqs=[0, 1, 3, 4])
    rep = load_aswf(p).integrity_report
    assert rep["rows_lost_by_row_seq"] == 1, f"Ожидалась 1 потерянная строка: {rep['rows_lost_by_row_seq']}"
    assert len(rep["row_seq_gaps"]) == 1
    assert rep["row_seq_gaps"][0]["after_slice"] == 1
    assert rep["row_seq_gaps"][0]["missing_rows"] == 1


def test_bez_propuskov_row_seq_granitsa(tmp_path):
    # мутанты 7/7b: sq[i] == sq[i-1] + 1 — пропуска нет, записей-пустышек тоже
    p = _build_v6(tmp_path / "пропуска_нет.aswf", _rows(4), row_seqs=[0, 1, 2, 3])
    result = load_aswf(p)
    rep = result.integrity_report
    assert rep["rows_lost_by_row_seq"] == 0
    assert rep["row_seq_gaps"] == [], f"Пустых записей зазоров быть не должно: {rep['row_seq_gaps']}"
    assert result.time_gaps is None, f"time_gaps должен быть None: {result.time_gaps}"


def test_baza_vremeni_propuskaet_bit6_s_nenulevym_ts(tmp_path):
    # мутант 8: строки с битом 6 несут НЕнулевой timestamp, но базой быть не могут
    flags = [32 | 64, 64, 0, 0]
    timestamps = [1790000060, 1790000120, 1790000180, 1790000240]
    p = _build_v6(tmp_path / "база_бит6.aswf", _rows(4), flags=flags, timestamps=timestamps,
                  durations=[60, 60, 60, 60])
    result = load_aswf(p)
    expected_t0 = 1790000180 - 60
    expected_iso = datetime.fromtimestamp(expected_t0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert result.t0_iso == expected_iso, f"t0_iso: ожидалось {expected_iso}, получено {result.t0_iso}"
    assert result.time_offsets_s[2] == pytest.approx(0.0)
    assert result.time_offsets_s[3] == pytest.approx(60.0)


def test_clock_back_ravnye_timestamp(tmp_path):
    # мутант 10: два подряд одинаковых timestamp при синхронных часах — это уже «невозрастающий»
    ts = [1790000060, 1790000120, 1790000120]
    p = _build_v6(tmp_path / "часы_равны.aswf", _rows(3), flags=[32, 0, 0], timestamps=ts)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        result = load_aswf(p)
    assert result.integrity_report["clock_back"] == 1, f"clock_back: {result.integrity_report['clock_back']}"
    # контроль: строго возрастающие — ноль
    ts_ok = [1790000060, 1790000120, 1790000180]
    p2 = _build_v6(tmp_path / "часы_растут.aswf", _rows(3), flags=[32, 0, 0], timestamps=ts_ok)
    assert load_aswf(p2).integrity_report["clock_back"] == 0


@pytest.mark.parametrize("case", ["70_strok_valid", "shov_valid", "export_bez_treilera"])
def test_stitched_legacy_false(tmp_path, case):
    # мутант 12: валидный трейлер (сегмент >64 строк / со швом) и kind="export" — не склейка
    if case == "70_strok_valid":
        p = _build_v6(tmp_path / "s70.aswf", _rows(70))
        want_joints = []
    elif case == "shov_valid":
        p = _build_v6(tmp_path / "sshov.aswf", _rows(6), rec_sessions=_SEAM_SESSIONS,
                      row_seqs=_SEAM_SEQ, flags=[32, 0, 0, 32, 0, 0])
        want_joints = [3]
    else:
        p = _build_v6(tmp_path / "sexp.aswf", _rows(70), kind="export", trailer=False,
                      rec_sessions=[7] * 35 + [9] * 35, row_seqs=list(range(70)))
        want_joints = [35]
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        rep = load_aswf(p).integrity_report
    if case != "export_bez_treilera":
        assert rep["trailer"] == "valid", f"Трейлер должен быть валиден: {rep['trailer']}"
    assert rep["joints"] == want_joints, f"joints: {rep['joints']}"
    assert rep["stitched_legacy"] is False, "Не склейка: stitched_legacy должен быть False"


def _rewrite_v6(src, dst, *, row_seq_first=None, junk=b""):
    # переписывает шапку v6: добавляет row_seq_first, пересчитывает hdr_crc32 и CRC трейлера, хвост после JSON
    data = open(src, "rb").read()
    hlen = struct.unpack("<I", data[4:8])[0]
    obj = json.loads(data[8:8 + hlen].rstrip(b" "))
    obj.pop("hdr_crc32")
    if row_seq_first is not None:
        obj["row_seq_first"] = row_seq_first
    head = json.dumps(obj, separators=(",", ":")).encode()[:-1]
    c = zlib.crc32(b"ASWF" + struct.pack("<I", hlen) + head) & 0xFFFFFFFF
    jb = head + b',"hdr_crc32":' + str(c).encode() + b"}" + junk
    jb += b" " * (hlen - len(jb))
    tr = bytearray(data[-64:])
    tr[28:32] = struct.pack("<I", c)
    tr[60:64] = struct.pack("<I", zlib.crc32(bytes(tr[:60])) & 0xFFFFFFFF)
    open(dst, "wb").write(data[:8] + jb + data[8 + hlen:-64] + bytes(tr))
    return str(dst)


def _seg_nonfirst(tmp_path, name, rfirst):
    p = _build_v6(tmp_path / (name + "_src.aswf"), _rows(3), row_seqs=[40, 41, 42], flags=[0, 0, 0])
    return _rewrite_v6(p, tmp_path / (name + ".aswf"), row_seq_first=rfirst)


def test_v6_segment_ne_pervyj_net_lozhnoj_poteri(tmp_path):
    # §9.1 п.6, §9.4: row_seq 40..42, row_seq_first=40 в шапке -> потерь нет
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        rep = load_aswf(_seg_nonfirst(tmp_path, "s40", 40)).integrity_report
        assert rep["trailer"] == "valid"
        assert rep["rows_lost_by_row_seq"] == 0 and rep["row_seq_gaps"] == []
        # без ключа row_seq_first - прежнее поведение (потеря 40)
        rep2 = load_aswf(_seg_nonfirst(tmp_path, "s40n", None)).integrity_report
    assert rep2["rows_lost_by_row_seq"] == 40


def test_v6_perestanovka_ne_poterya(tmp_path):
    # §9.4: 0,2,1,3 - все строки на месте; 0,2,3 - потеря 1
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        p = _build_v6(tmp_path / "perm.aswf", _rows(4), row_seqs=[0, 2, 1, 3])
        rep = load_aswf(p).integrity_report
        p2 = _build_v6(tmp_path / "lost.aswf", _rows(3), row_seqs=[0, 2, 3])
        rep2 = load_aswf(p2).integrity_report
    assert rep["rows_lost_by_row_seq"] == 0 and rep["reorders"] == 1
    assert rep2["rows_lost_by_row_seq"] == 1


def test_v6_ostatok_posle_json_shapki_preduprezhdenie(tmp_path):
    # §9.1 п.1: непробельный хвост после JSON внутри hlen - предупреждение, не отказ
    p = _build_v6(tmp_path / "mus_src.aswf", _rows(3))
    q = _rewrite_v6(p, tmp_path / "mus.aswf", junk=b" #junk")
    with pytest.warns(UserWarning, match="остаток после JSON"):
        res = load_aswf(q)
    assert res.counts.shape == (3, CH)
    assert res.integrity_report["hdr_crc_ok"] is True


# ---------------------------------------------------------------------------
# Правки загрузчика K3, K4, K7, K8 (2026-12-12, эталон ASWF_V6_SPEC.md, коммит 124794e).
# ---------------------------------------------------------------------------

def _v6_layout(path):
    # смещение строк P, шаг строки S и карта смещений полей - из шапки файла
    data = open(path, "rb").read()
    hlen = struct.unpack("<I", data[4:8])[0]
    hdr = json.loads(data[8:8 + hlen].rstrip(b" "))
    off = {f["name"]: f["offset"] for f in hdr["row_fields"]}
    return 8 + hlen + hdr["baseline"]["channels"] * 4, hdr["row_stride"], off


def _poke_row(path, i, name, raw):
    # портит байты поля name строки i БЕЗ пересчёта CRC строки (строка получает неверный CRC)
    P, S, off = _v6_layout(path)
    data = bytearray(open(path, "rb").read())
    o = P + i * S + off[name]
    data[o:o + len(raw)] = raw
    open(path, "wb").write(bytes(data))
    return str(path)


def _resign_hdr(src, dst, mutate):
    # правит JSON шапки функцией mutate(obj) и подписывает hdr_crc32 заново (трейлер не трогает)
    data = open(src, "rb").read()
    hlen = struct.unpack("<I", data[4:8])[0]
    obj = json.loads(data[8:8 + hlen].rstrip(b" "))
    obj.pop("hdr_crc32")
    mutate(obj)
    head = json.dumps(obj, separators=(",", ":")).encode()[:-1]
    c = zlib.crc32(b"ASWF" + data[4:8] + head) & 0xFFFFFFFF
    jb = head + b',"hdr_crc32":' + str(c).encode() + b"}"
    jb += b" " * (hlen - len(jb))
    open(dst, "wb").write(data[:8] + jb + data[8 + hlen:])
    return str(dst)


def _as_v5(obj):
    # шапка v5: версия 5 и нет полей v6 (rec_session, row_seq, row_flags)
    obj["version"] = 5
    obj["row_fields"] = [f for f in obj["row_fields"]
                         if f["name"] not in ("rec_session", "row_seq", "row_flags")]


def _load_quiet(p):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = load_aswf(p)
    return res, [str(x.message) for x in w]


def test_k3_bit5_i_row_seq_k_poteryano_k_strok(tmp_path):
    # Э§6.9: первая строка сессии с битом 5 и row_seq=k>0 - k строк потеряно на плате; row_seq_first в шапке этого не отменяет
    for name, rfirst in (("a", None), ("b", 5)):
        src = _build_v6(tmp_path / f"k3{name}_src.aswf", _rows(3), row_seqs=[5, 6, 7], flags=[32, 0, 0])
        rep = _load_quiet(_rewrite_v6(src, tmp_path / f"k3{name}.aswf", row_seq_first=rfirst))[0].integrity_report
        assert rep["rows_lost_by_row_seq"] == 5, name
        assert [g["missing_rows"] for g in rep["row_seq_gaps"]] == [5], name


def test_k3_bit5_pri_smene_sessii_vnutri_fajla(tmp_path):
    # Э§6.9: смена сессии, первая строка новой сессии с битом 5 и row_seq=3 - потеряно 3
    p = _build_v6(tmp_path / "k3s.aswf", _rows(4), rec_sessions=[7, 7, 8, 8],
                  row_seqs=[0, 1, 3, 4], flags=[32, 0, 32, 0])
    rep = _load_quiet(p)[0].integrity_report
    assert rep["rows_lost_by_row_seq"] == 3


def test_k3_ne_lomaet_nachalnyj_propusk_vtorogo_segmenta(tmp_path):
    # поведение вьюера сохранено: не первый сегмент (без бита 5, row_seq_first == row_seq первой строки) - не потеря;
    # бит 5 при row_seq=0 - тоже не потеря
    rep = _load_quiet(_seg_nonfirst(tmp_path, "k3n", 40))[0].integrity_report
    assert rep["rows_lost_by_row_seq"] == 0 and rep["row_seq_gaps"] == []
    rep0 = _load_quiet(_build_v6(tmp_path / "k30.aswf", _rows(3)))[0].integrity_report
    assert rep0["rows_lost_by_row_seq"] == 0


def test_k4_stroka_s_plohim_crc_ne_beretsya_v_uchet_po_klyuchu(tmp_path):
    # Э§6.9: порченая строка (row_seq=9, CRC неверен) в учёт не берётся: нет ложной потери 6 и перестановки;
    # её ключ не подтверждён, поэтому номер 2 числится не полученным (потеря 1); строка остаётся в данных
    p = _build_v6(tmp_path / "k4.aswf", _rows(4), row_seqs=[0, 1, 2, 3])
    _poke_row(p, 2, "row_seq", struct.pack("<I", 9))
    res, _w = _load_quiet(p)
    rep = res.integrity_report
    assert res.counts.shape[0] == 4
    assert rep["bad"] == 1 and rep["bad_rows"] == [2]
    assert rep["rows_lost_by_row_seq"] == 1
    assert [(g["after_slice"], g["missing_rows"]) for g in rep["row_seq_gaps"]] == [(1, 1)]
    assert rep["reorders"] == 0
    assert rep["key_excluded_bad_crc"] == 1


def test_k4_stroka_s_plohim_crc_ne_daet_shva(tmp_path):
    # порченая rec_session последней строки не создаёт шва (Э§6.11 опирается на ключи строк)
    p = _build_v6(tmp_path / "k4j.aswf", _rows(4))
    _poke_row(p, 3, "rec_session", struct.pack("<I", 99))
    rep = _load_quiet(p)[0].integrity_report
    assert rep["bad"] == 1 and rep["joints"] == []
    # контроль: та же подмена с верным CRC строки - шов есть (счёт не отключён совсем)
    P, S, off = _v6_layout(p)
    data = bytearray(open(p, "rb").read())
    a = P + 3 * S
    data[a + S - 4:a + S] = struct.pack("<I", zlib.crc32(bytes(data[a:a + S - 4])) & 0xFFFFFFFF)
    open(p, "wb").write(bytes(data))
    assert _load_quiet(p)[0].integrity_report["joints"] == [3]


def test_k7_hdr_crc32_proveryaetsya_u_v5(tmp_path):
    # Э§6.2: hdr_crc32 - при любой version, если ключ есть
    src = _build_v6(tmp_path / "k7_src.aswf", _rows(3), trailer=False)
    good = _resign_hdr(src, tmp_path / "k7ok.aswf", _as_v5)
    res, w = _load_quiet(good)
    assert res.integrity_report["hdr_crc_ok"] is True
    assert not any("hdr_crc32" in m for m in w)
    bad = tmp_path / "k7bad.aswf"
    bad.write_bytes(open(good, "rb").read().replace(b'"interval_sec":60', b'"interval_sec":61', 1))
    res, w = _load_quiet(str(bad))
    assert res.integrity_report["hdr_crc_ok"] is False
    assert any("hdr_crc32" in m for m in w)


def test_k7_klyuch_ishchetsya_v_razobrannom_obekte(tmp_path):
    # текст после закрывающей } шапки с подстрокой ,"hdr_crc32": в поиск ключа не входит
    p = _build_v6(tmp_path / "k7j_src.aswf", _rows(3))
    q = _rewrite_v6(p, tmp_path / "k7j.aswf", junk=b' #,"hdr_crc32":1')
    res, w = _load_quiet(q)
    assert res.integrity_report["hdr_crc_ok"] is True
    assert any("остаток после JSON" in m for m in w)
    assert not any("hdr_crc32" in m for m in w)


def test_k8_row_stride_ne_raven_offset_crc32_plus_4_otkaz(tmp_path):
    # Э§2: row_stride обязан быть равен offset(crc32)+4, иначе файл не v6
    src = _build_v6(tmp_path / "k8_src.aswf", _rows(3))
    q = _resign_hdr(src, tmp_path / "k8.aswf", lambda o: o.update(row_stride=o["row_stride"] + 4))
    with pytest.raises(ValueError, match="row_stride"):
        load_aswf(q)


def test_k8_row_stride_ne_bolshe_64_otkaz_a_v5_chitaetsya(tmp_path):
    # Э§2: S <= 64 - не v6 (channels=8 даёт S=58, offset(crc32)+4 == S выполнено - отказ именно по S <= 64)
    p = _build_v6(tmp_path / "k8s.aswf", [[10] + [1] * 7 for _ in range(3)], channels=8, trailer=False)
    with pytest.raises(ValueError, match="row_stride"):
        load_aswf(p)
    # v1-v5 правило не затрагивает: тот же файл с version=5 читается
    q = _resign_hdr(p, tmp_path / "k8s5.aswf", _as_v5)
    assert _load_quiet(q)[0].counts.shape == (3, 8)
