from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import struct
import json
import warnings
import zlib
import numpy as np
from awf.model.spectrogram import Calibration, Spectrogram

_DTYPE_SIZE = {"uint16": 2, "uint32": 4, "float32": 4}
_DTYPE_FMT  = {"uint16": "<H", "uint32": "<I", "float32": "<f"}


def _epoch_s_to_iso(sec) -> str | None:
    if sec is None:
        return None
    try:
        return datetime.fromtimestamp(float(sec), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (OSError, OverflowError, ValueError):
        return None


def _read_scalar(buf: bytes, off: int, dtype: str):
    fmt = _DTYPE_FMT.get(dtype)
    if fmt is None:
        raise ValueError(f"ASWF: неизвестный dtype {dtype!r}")
    return struct.unpack_from(fmt, buf, off)[0]


def _rle_decode_row(buf: bytes, pos: int, n_channels: int):
    """Декодирует один RLE-спектр v3. Возвращает (tuple_counts, new_pos)."""
    spec: list[int] = []
    while len(spec) < n_channels:
        if pos + 2 > len(buf):
            raise ValueError(f"ASWF: RLE: EOF при декодировании спектра (pos={pos})")
        v = struct.unpack_from("<H", buf, pos)[0]
        pos += 2
        if v < 0x8000:
            spec.append(v)
        elif v < 0xFFFF:
            spec.extend([0] * (v & 0x7FFF))
        else:
            raise ValueError("ASWF: RLE: зарезервированное значение 0xFFFF")
    return tuple(spec[:n_channels]), pos


def _verify_row_crc32(raw_rows: np.ndarray, covers: int, stored_crc: np.ndarray) -> dict:
    """Задача #DATA-1a: пер-строчная проверка CRC32 (ASWF v4). CRC покрывает первые `covers`
    байт строки (spectrum..dose_rate), zlib-совместим (init/финал XOR 0xFFFFFFFF, poly EDB88320).
    Возвращает отчёт: checked/ok/bad + индексы битых строк (до 64) + статус."""
    n = int(raw_rows.shape[0])
    bad: list[int] = []
    for i in range(n):
        calc = zlib.crc32(raw_rows[i, :covers].tobytes()) & 0xFFFFFFFF
        if calc != int(stored_crc[i]):
            bad.append(i)
    return {"algo": "crc32", "checked": n, "ok": n - len(bad), "bad": len(bad),
            "bad_rows": bad[:64], "status": "ok" if not bad else "corrupt"}


def _v6_fields(hdr):
    """Извлекает карту полей строки: имя -> смещение (int)."""
    return {f["name"]: f["offset"] for f in hdr.get("row_fields") or []}


def _v6_hdr_crc_ok(prefix, hlen, hdr, obj_end=None):
    """Проверка CRC32 шапки (любая версия файла).

    Позиция ключа ищется только внутри разобранного JSON-объекта;
    остаток после закрывающей «}» в поиск не входит.
    """
    fields = _v6_fields(hdr)
    if "hdr_crc32" not in hdr:
        return False if "row_seq" in fields else None
    json_block = prefix[8:8 + hlen]
    if obj_end is not None:
        json_block = json_block[:obj_end]
    pos = json_block.rfind(b',"hdr_crc32":')
    if pos < 0:
        return False
    try:
        stored = int(hdr["hdr_crc32"])
    except (TypeError, ValueError):
        return False
    return stored == (zlib.crc32(prefix[:8 + pos]) & 0xFFFFFFFF)


def _v6_row_crc_good(raw, hdr):
    """Строка с неверным CRC не берётся в учёт по ключу (§6.9);
    нет дескриптора crc32 или он неприменим — все строки годны."""
    n = int(raw.shape[0])
    good = np.ones(n, dtype=bool)
    cfd = next((f for f in hdr.get("row_fields") or [] if f.get("name") == "crc32"), None)
    if cfd is None or n == 0:
        return good
    coff = int(cfd["offset"])
    covers = int(cfd.get("covers", coff))
    if not (0 < covers <= raw.shape[1] - 4 and coff + 4 <= raw.shape[1]):
        return good
    stored = np.ascontiguousarray(raw[:, coff:coff + 4]).view("<u4").ravel()
    for i in range(n):
        good[i] = (zlib.crc32(raw[i, :covers].tobytes()) & 0xFFFFFFFF) == int(stored[i])
    return good


def _v6_trailer_ok(tail, hdr, n_rows, last_row_seq):
    """Проверяет 64-байтный трейлер ASWT."""
    if len(tail) != 64:
        return False
    try:
        (magic, tver, tlen, rows, _sqf, sqlast, seg_seq, rec_sess,
         h_crc, _r4, _sat, _satl, _rli, _sfl, _sat2, _r4b, t_crc) = \
            struct.unpack("<4sHHIIIIII4sIIIII4sI", tail)
    except (struct.error, TypeError, ValueError):
        return False
    if magic != b"ASWT" or tver != 1 or tlen != 64:
        return False
    if (zlib.crc32(tail[:60]) & 0xFFFFFFFF) != t_crc:
        return False
    if rows != n_rows:
        return False
    kind = hdr.get("kind")
    if kind in ("segment", "export"):
        if rec_sess != int(hdr.get("rec_session", 0) or 0):
            return False
    if h_crc != hdr.get("hdr_crc32"):
        return False
    expected_seg = hdr.get("seg_seq") if kind == "segment" else 0
    if seg_seq != expected_seg:
        return False
    if n_rows != 0 and sqlast != last_row_seq:
        return False
    return True


def _v6_inspect(prefix, hlen, hdr, payload, row_stride, n_rows_file, n_rows, real_time_s, time_offsets_s, interval, hdr_ok=None):
    """Диагностика v6-файла: трейлер, зазоры row_seq, часы, сессии."""
    fields = _v6_fields(hdr)
    if "row_seq" not in fields or "rec_session" not in fields or "row_flags" not in fields:
        return None

    if n_rows_file == 0:
        raw = np.empty((0, row_stride), dtype=np.uint8)
    else:
        raw = np.frombuffer(payload[:n_rows_file * row_stride], dtype=np.uint8).reshape(n_rows_file, row_stride)

    rs = np.ascontiguousarray(raw[:, fields["rec_session"]:fields["rec_session"] + 4]).view("<u4").ravel().astype(np.int64)
    sq = np.ascontiguousarray(raw[:, fields["row_seq"]:fields["row_seq"] + 4]).view("<u4").ravel().astype(np.int64)
    fl = np.ascontiguousarray(raw[:, fields["row_flags"]:fields["row_flags"] + 2]).view("<u2").ravel().astype(np.int64)

    # Э§6.9: строка с неверным CRC в учёт по ключу не берётся
    good = _v6_row_crc_good(raw, hdr)
    gidx = np.flatnonzero(good)            # исходные индексы строк с верным CRC
    grs, gsq, gfl = rs[gidx], sq[gidx], fl[gidx]
    m = int(np.searchsorted(gidx, n_rows))  # сколько годных строк среди первых n_rows

    tail = payload[n_rows_file * row_stride:]
    last_seq = int(sq[-1]) if n_rows_file else None
    trailer_valid = len(tail) == 64 and _v6_trailer_ok(tail, hdr, n_rows_file, last_seq)
    kind = hdr.get("kind")

    # швы (правило 9.2)
    joints = []
    for j in range(1, len(gidx)):
        if (grs[j] != grs[j - 1]
                or gsq[j] != (gsq[j - 1] + 1) % (2 ** 32)
                or (gfl[j] & ((1 << 4) | (1 << 5) | (1 << 7))) != 0):
            joints.append(int(gidx[j]))

    stitched_legacy = (kind == "segment" and not trailer_valid
                       and (n_rows_file > 64 or len(joints) > 0))

    # зазоры по row_seq
    gaps = []
    # п. 9.1 п.6 / 9.4: в НЕ первом сегменте сессии row_seq[0] = row_seq_first > 0 - норма, не потеря
    _first_ok = (kind == "segment" and m > 0 and "row_seq_first" in hdr
                 and hdr["row_seq_first"] + int(gidx[0]) == int(gsq[0]))
    if m > 0 and gsq[0] > 0:
        if gfl[0] & (1 << 5):
            gaps.append({"after_slice": -1, "missing_rows": int(gsq[0]),
                         "gap_s": float(gsq[0] * interval) if interval > 0 else float("nan"),
                         "by": "row_seq_session"})
        elif kind != "export" and not _first_ok:
            gaps.append({"after_slice": -1, "missing_rows": int(gsq[0]),
                         "gap_s": float(gsq[0] * interval) if interval > 0 else float("nan"),
                         "by": "row_seq_session"})
    _sess_sorted = {}
    for j in range(1, m):
        if grs[j] == grs[j - 1]:
            if gsq[j] > gsq[j - 1] + 1:
                # п. 9.4: перестановка не потеря - считаем значения, которых нет в сессии вообще
                _sv = _sess_sorted.get(int(grs[j]))
                if _sv is None:
                    _sv = _sess_sorted[int(grs[j])] = np.unique(gsq[grs == grs[j]])
                _present = int(np.searchsorted(_sv, gsq[j], "left") - np.searchsorted(_sv, gsq[j - 1], "right"))
                missing = gsq[j] - gsq[j - 1] - 1 - _present
                if missing <= 0:
                    continue
                gaps.append({"after_slice": int(gidx[j - 1]), "missing_rows": int(missing),
                             "gap_s": float(missing * interval) if interval > 0 else float("nan"),
                             "by": "row_seq"})
        else:
            if gsq[j] > 0:
                gaps.append({"after_slice": int(gidx[j - 1]), "missing_rows": int(gsq[j]),
                             "gap_s": float(gsq[j] * interval) if interval > 0 else float("nan"),
                             "by": "row_seq_session"})

    # перестановки
    reorders = sum(1 for j in range(1, m) if grs[j] == grs[j - 1] and gsq[j] <= gsq[j - 1])

    # временная ось (правило 9.5)
    t0 = None
    offs = None
    clock_back = 0
    if "timestamp" in fields and n_rows > 0:
        off_ts = fields["timestamp"]
        ts = np.ascontiguousarray(raw[:n_rows, off_ts:off_ts + 4]).view("<u4").ravel().astype(np.float64)
        dur = np.array(real_time_s[:n_rows], dtype=np.float64)
        ok = ((fl[:n_rows] & (1 << 6)) == 0) & (ts > 0)
        if ok.any():
            b = int(np.argmax(ok))
            t0 = float(ts[b] - dur[b])
            offs = np.array(time_offsets_s[:n_rows], dtype=np.float64) - float(time_offsets_s[b])
            offs[ok] = (ts[ok] - dur[ok]) - t0
            ok_idx = np.where(ok)[0]
            for j in range(1, len(ok_idx)):
                if ts[ok_idx[j]] <= ts[ok_idx[j - 1]]:
                    clock_back += 1
            if clock_back:
                warnings.warn(f"ASWF: часы переставлены ({clock_back} строк с невозрастающим timestamp)")

    report = {
        "kind": kind,
        "hdr_crc_ok": hdr_ok,
        "trailer": "valid" if trailer_valid else ("invalid" if len(tail) else "absent"),
        "stitched_legacy": bool(stitched_legacy),
        "joints": joints[:256],
        "row_seq_gaps": gaps[:256],
        "rows_lost_by_row_seq": int(sum(g["missing_rows"] for g in gaps)),
        "reorders": int(reorders),
        "clock_back": int(clock_back),
        "sessions": int(len(set(rs[:n_rows].tolist()))),
        "key_excluded_bad_crc": int(n_rows_file - len(gidx)),
    }

    return {"trailer_valid": bool(trailer_valid), "report": report,
            "time_offsets": offs, "t0": (float(t0) if t0 is not None else None),
            "gaps": gaps}

def load_aswf(path, *, max_slices: int | None = None) -> Spectrogram:
    path = Path(path)
    with open(path, "rb") as f:
        # отпечаток до чтения: «Сохранить как» поверх источника сверит его с диском
        opened = hashlib.file_digest(f, "sha256").hexdigest()
        f.seek(0)
        head = f.read(8)
        if len(head) < 8:
            raise ValueError(f"ASWF: файл обрезан (< 8 байт): {path}")
        if head[:4] != b"ASWF":
            raise ValueError(f"ASWF: неверная сигнатура файла: {path}")
        header_len = struct.unpack("<I", head[4:8])[0]

        raw_header = f.read(header_len)
        try:
            _htxt = raw_header.split(b"\x00")[0].strip().decode("utf-8")
            hdr, _hend = json.JSONDecoder().raw_decode(_htxt)
            _hrest = _htxt[_hend:].strip()
            if _hrest and int(hdr.get("version") or 1) < 6:
                raise json.JSONDecodeError("Extra data", _htxt, _hend)  # v1-v5: прежний отказ
            if _hrest:  # п. 9.1 п.1: остаток после JSON - предупреждение, не отказ
                warnings.warn(f"ASWF: {path}: непробельный остаток после JSON шапки проигнорирован")
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"ASWF: повреждённый/обрезанный заголовок {path}: {exc}") from exc

        # Э§4, Э§6.2: hdr_crc32 проверяется при любой version, ключ ищется внутри разобранного объекта шапки
        _hseg = raw_header.split(b"\x00")[0]
        _hobj_end = (len(_hseg) - len(_hseg.lstrip())) + len(_htxt[:_hend].encode("utf-8"))
        _hdr_ok = _v6_hdr_crc_ok(head + raw_header, header_len, hdr, _hobj_end)
        if _hdr_ok is False:
            warnings.warn("ASWF: hdr_crc32 шапки не сходится — шапка повреждена")
        n_channels = int(hdr.get("channels") or 0)
        if n_channels <= 0:
            raise ValueError(f"ASWF: неверное число каналов: {n_channels}")
        version  = int(hdr.get("version") or 1)
        interval = float(hdr.get("interval_sec") or 0.0)
        # Задача #DATA-4: спека фиксирует dtype="uint16", byte_order="little"; иное значение
        # молча дало бы кашу при разборе — честный отказ.
        _dt = hdr.get("dtype"); _bo = hdr.get("byte_order")
        if _dt not in (None, "uint16") or _bo not in (None, "little"):
            raise ValueError(f"ASWF: неподдерживаемые dtype/byte_order: {_dt!r}/{_bo!r} ({path})")
        counts_bytes = n_channels * 2

        # --- Задача #197: baseline section (v3) ---
        baseline_arr = None
        baseline_bytes = 0
        if version >= 3 and "baseline" in hdr:
            bi = hdr["baseline"]
            # #ASWF4-1/#DATA-4: спека — B = (channels ?? count ?? 0) × 4; нет обоих ключей
            # (или 0/null) → секции нет, payload сразу за шапкой.
            bl_count = int(bi.get("channels") or bi.get("count") or 0)
            baseline_bytes = bl_count * 4
            if baseline_bytes:
                bl_raw = f.read(baseline_bytes)
                if len(bl_raw) < baseline_bytes:
                    warnings.warn(f"ASWF: {path}: baseline section обрезан ({len(bl_raw)} < {baseline_bytes} байт)")
                    baseline_bytes = len(bl_raw)
                else:
                    baseline_arr = np.frombuffer(bl_raw, dtype="<u4").astype(np.int64)

        f.seek(0, 2)
        file_size = f.tell()
        data_off  = 8 + header_len + baseline_bytes

        # --- row_fields (v3) vs row_time (v2) vs v1 ---
        use_fields = version >= 3 and "row_fields" in hdr
        compressed = use_fields and bool(hdr.get("compressed", False))

        if use_fields:
            all_fields = {fd["name"]: fd for fd in hdr["row_fields"]}
            # non-spectrum fields sorted by offset
            nonspec = sorted(
                [(fd["name"], fd) for fd in hdr["row_fields"] if fd["name"] != "spectrum"],
                key=lambda x: int(x[1]["offset"]))
            row_stride = int(hdr.get("row_stride") or 0)
        else:
            all_fields = {}
            nonspec    = []
            row_stride = int(hdr.get("row_stride") or counts_bytes)

        # Э§2: у v6 row_stride обязан быть равен offset(crc32) + 4 и больше 64, иначе файл не v6 (v1-v5 не затрагиваются)
        if version >= 6 and use_fields and not compressed:
            _crcf = all_fields.get("crc32")
            if row_stride <= 64 or (_crcf is not None and row_stride != int(_crcf["offset"]) + 4):
                raise ValueError(f"ASWF: row_stride={row_stride} не соответствует v6 (нужно offset(crc32)+4 и > 64): {path}")
        if not compressed and row_stride < counts_bytes:
            raise ValueError(f"ASWF: row_stride={row_stride} < counts_bytes={counts_bytes}")

        # --- row count ---
        if compressed:
            n_rows_file = None
            _tail_pending = 0
        else:
            n_rows_file = (file_size - data_off) // row_stride
            _tail = (file_size - data_off) % row_stride
            _tail_pending = _tail   # v6: решается после разбора трейлера (_v6_inspect)

        saved_rows = hdr.get("saved_rows")
        if saved_rows is None or int(saved_rows) <= 0:
            n_rows = n_rows_file
        else:
            n_rows = int(saved_rows)
            if n_rows_file is not None:
                n_rows = min(n_rows, n_rows_file)

        if max_slices is not None and n_rows is not None:
            n_rows = min(n_rows, max_slices)

        f.seek(data_off)
        payload = f.read()

    # Задача #DATA-1: отчёт целостности (per-row CRC32 v4); None если контроля нет в файле.
    integrity_report = None

    # ========================= UNCOMPRESSED =========================
    if not compressed:
        if not n_rows or n_rows < 1:
            raise ValueError(f"ASWF: нет строк данных: {path}")
        raw_rows = (np.frombuffer(payload[:n_rows * row_stride], dtype=np.uint8)
                    .reshape(n_rows, row_stride))
        counts = (np.ascontiguousarray(raw_rows[:, :counts_bytes])
                  .view("<u2").reshape(n_rows, n_channels).astype(np.uint16, copy=True))

        # duration
        if use_fields and "duration" in all_fields:
            fd = all_fields["duration"]
            off = int(fd["offset"]); sz = _DTYPE_SIZE.get(fd.get("dtype", "uint16"), 2)
            npdt = "<u4" if sz == 4 else "<u2"
            real_time_s = (np.ascontiguousarray(raw_rows[:, off:off+sz])
                           .view(npdt).ravel().astype(np.float64))
        else:
            rt_meta = hdr.get("row_time") or None
            if rt_meta and row_stride > counts_bytes:
                off  = int(rt_meta.get("offset") or counts_bytes)
                npdt = "<u4" if str(rt_meta.get("dtype","uint16")) == "uint32" else "<u2"
                sz   = 4 if npdt == "<u4" else 2
                real_time_s = (np.ascontiguousarray(raw_rows[:, off:off+sz])
                               .view(npdt).ravel().astype(np.float64))
            else:
                real_time_s = np.full(n_rows, interval if interval > 0 else np.nan, dtype=np.float64)

        # timestamp (v3)
        timestamps = None
        if use_fields and "timestamp" in all_fields:
            fd = all_fields["timestamp"]; off = int(fd["offset"])
            timestamps = (np.ascontiguousarray(raw_rows[:, off:off+4])
                          .view("<u4").ravel().astype(np.float64))

        # GPS (v3)
        gps_track = None
        if use_fields and "latitude" in all_fields and "longitude" in all_fields:
            lat_fd = all_fields["latitude"]; lon_fd = all_fields["longitude"]
            lats = (np.ascontiguousarray(raw_rows[:, int(lat_fd["offset"]):int(lat_fd["offset"])+4])
                    .view("<f4").ravel().astype(np.float64))
            lons = (np.ascontiguousarray(raw_rows[:, int(lon_fd["offset"]):int(lon_fd["offset"])+4])
                    .view("<f4").ravel().astype(np.float64))
            gps_track = np.column_stack([lats, lons])

        # dose_rate (v3: имя dose_rate_usv_h; v4: имя dose_rate — принимаем оба)
        dose_rate_usv_h = None
        _dose_name = ("dose_rate_usv_h" if "dose_rate_usv_h" in all_fields
                      else ("dose_rate" if "dose_rate" in all_fields else None))
        if use_fields and _dose_name:
            fd = all_fields[_dose_name]; off = int(fd["offset"])
            dose_rate_usv_h = (np.ascontiguousarray(raw_rows[:, off:off+4])
                               .view("<f4").ravel().astype(np.float64))

        # temperature (v5, #DATA-2): температура детектора °C; NaN = прибор ещё не отдал
        temperature_c = None
        if use_fields and "temperature" in all_fields:
            fd = all_fields["temperature"]; off = int(fd["offset"])
            temperature_c = (np.ascontiguousarray(raw_rows[:, off:off+4])
                             .view("<f4").ravel().astype(np.float64))

        # Задача #DATA-1a: проверка целостности per-row CRC32 (v4/v5 — offset/covers из row_fields).
        if use_fields and "crc32" in all_fields:
            cfd = all_fields["crc32"]
            covers = int(cfd.get("covers", cfd.get("offset", 0)))
            coff = int(cfd["offset"])
            if 0 < covers <= row_stride - 4 and coff + 4 <= row_stride:
                stored_crc = np.ascontiguousarray(raw_rows[:, coff:coff+4]).view("<u4").ravel()
                integrity_report = _verify_row_crc32(raw_rows, covers, stored_crc)
                integrity_report["version"] = version

    # ========================== COMPRESSED ==========================
    else:
        rows_counts: list = []
        field_vals: dict[str, list] = {name: [] for name, _ in nonspec}
        pos = 0
        while pos < len(payload):
            if max_slices is not None and len(rows_counts) >= max_slices:
                break
            spec_tuple, pos = _rle_decode_row(payload, pos, n_channels)
            rows_counts.append(spec_tuple)
            for name, fd in nonspec:
                dtype = fd.get("dtype", "uint16")
                field_vals[name].append(_read_scalar(payload, pos, dtype))
                pos += _DTYPE_SIZE.get(dtype, 2)

        n_rows = len(rows_counts)
        if n_rows < 1:
            raise ValueError(f"ASWF: нет строк данных (compressed): {path}")
        counts = np.array(rows_counts, dtype=np.uint16)

        dur_list = field_vals.get("duration")
        real_time_s = (np.array(dur_list, dtype=np.float64) if dur_list
                       else np.full(n_rows, interval if interval > 0 else np.nan, dtype=np.float64))

        ts_list = field_vals.get("timestamp")
        timestamps = np.array(ts_list, dtype=np.float64) if ts_list else None

        lat_list = field_vals.get("latitude")
        lon_list = field_vals.get("longitude")
        gps_track = (np.column_stack([lat_list, lon_list])
                     if lat_list and lon_list else None)

        dose_list = field_vals.get("dose_rate_usv_h") or field_vals.get("dose_rate")
        dose_rate_usv_h = np.array(dose_list, dtype=np.float64) if dose_list else None

        temp_list = field_vals.get("temperature")
        temperature_c = np.array(temp_list, dtype=np.float64) if temp_list else None

        # Задача #DATA-1a: CRC покрывает сырую (несжатую) раскладку строки; в RLE-режиме
        # исходные байты не восстанавливаем — помечаем контроль как пропущенный.
        if "crc32" in field_vals:
            integrity_report = {"algo": "crc32", "checked": 0, "ok": 0, "bad": 0,
                                "bad_rows": [], "status": "skipped_compressed", "version": version}

    # ========================= TIME AXIS ===========================
    real_time_s_adj = real_time_s.copy()
    if interval > 0:
        real_time_s_adj[real_time_s_adj == 0.0] = interval

    time_offsets_s = np.zeros(n_rows, dtype=np.float64)
    if n_rows > 1:
        time_offsets_s[1:] = np.cumsum(real_time_s_adj[:-1])

    # override with per-row absolute timestamps where valid (v3)
    # Задача #DATA-5: раньше принимался ЛЮБОЙ timestamp>0. Строка с несинхронизированным/сброшенным
    # NTP-временем (0<ts<<started_at, напр. аптайм ~3 c) давала offset ≈ -started_at (~-1.78e9),
    # растягивая ось времени графика сечений в ×1e9 и рисуя фейковую диагональ «суммарный cps».
    # Принимаем timestamp, только если он — правдоподобная абсолютная эпоха возле started_at.
    if timestamps is not None:
        started_at = float(hdr.get("started_at") or 0.0)
        if started_at > 0:
            _one_year = 366.0 * 24 * 3600
            valid = (np.isfinite(timestamps)
                     & (timestamps >= started_at - 60.0)
                     & (timestamps <= started_at + _one_year))
            if valid.any():
                time_offsets_s[valid] = timestamps[valid] - started_at

    live_time_s = real_time_s_adj.copy()

    # Задача #DATA-6: разрывы во времени = вероятные потерянные/пропущенные сегменты (прибор держит
    # кольцевой буфер, старые сегменты авто-удаляются). Разрыв — шаг между соседними строками
    # заметно больше ожидаемой длительности строки. Показывается в отчёте целостности.
    time_gaps = None
    if n_rows > 1 and interval > 0:
        _dt = np.diff(time_offsets_s)
        _exp = np.where(real_time_s_adj[:-1] > 0.0, real_time_s_adj[:-1], interval)
        _extra = _dt - _exp
        _gi = np.where(_extra > interval * 0.5)[0]
        if _gi.size:
            time_gaps = [{"after_slice": int(i), "gap_s": float(_extra[i]),
                          "missing_rows": int(round(float(_extra[i]) / interval))} for i in _gi]

    # ASWF v6 (п. 9.1–9.5): трейлер, hdr_crc32, стыки старой склейки, потери по row_seq, база времени
    _v6 = None
    if not compressed:
        _v6 = _v6_inspect(head + raw_header, header_len, hdr, payload, row_stride, n_rows_file,
                          n_rows, real_time_s, time_offsets_s, interval, hdr_ok=_hdr_ok)
        if _tail_pending and not (_v6 and _v6["trailer_valid"]):
            warnings.warn(f"ASWF: {path}: {_tail_pending} байт неполного последнего интервала отброшены")
    if _v6 is not None:
        if _v6["time_offsets"] is not None:
            time_offsets_s = _v6["time_offsets"]
        time_gaps = _v6["gaps"] or None
        if integrity_report is not None:
            integrity_report.update(_v6["report"])
    elif _hdr_ok is not None and integrity_report is not None:
        integrity_report["hdr_crc_ok"] = _hdr_ok   # K7: ключ hdr_crc32 проверен и у файлов без полей v6

    # ====================== CALIBRATION / t0 =======================
    # Задача #DATA-1b/1c: межсегментные контроли (seg_seq/total_at_open) в сшитом файле вьюера
    # проверить нельзя (одна шапка) — прикладываем как информацию к отчёту, если есть.
    if integrity_report is not None:
        if hdr.get("seg_seq") is not None:
            integrity_report["seg_seq"] = int(hdr["seg_seq"])
        if hdr.get("total_at_open") is not None:
            integrity_report["total_at_open"] = int(hdr["total_at_open"])

    cal = hdr.get("calibration")
    calibration = (Calibration(coeffs=np.asarray(cal, dtype=np.float64)) if cal
                   else Calibration(coeffs=np.array([0.0, 1.0], dtype=np.float64)))
    # Задача #DATA-4: started_at == 0 = «NTP не синхронизирован» (спека) — t0 неизвестен,
    # ось относительна; без гейта фиктивно показывался 1970-01-01.
    _t0 = hdr.get("started_at")
    t0_iso = _epoch_s_to_iso(_t0) if _t0 else None
    if _v6 is not None and _v6["t0"]:
        t0_iso = _epoch_s_to_iso(_v6["t0"])   # v6: база — первая строка со снятым битом 6

    sg = Spectrogram(
        counts=counts,
        calibration=calibration,
        time_offsets_s=time_offsets_s,
        real_time_s=real_time_s,
        live_time_s=live_time_s,
        t0_iso=t0_iso,
        source_path=str(path),
        baseline=baseline_arr,
        dose_rate_usv_h=dose_rate_usv_h,
        gps_track=gps_track,
        temperature_c=temperature_c,
        integrity_report=integrity_report,
        time_gaps=time_gaps,
    )
    sg.legacy_fingerprint = opened  # type: ignore[attr-defined]
    return sg