"""Модуль чтения и записи ASWF v7/v8 (ASW7, ASW8) через вендорный SDK."""
from __future__ import annotations

import array
import hashlib
import math
import os
import shutil
import struct
import warnings
from uuid import uuid4
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from awf._vendor.aswf import AswfReader, AswfWriter, AswfError, Spectrum
from awf._vendor.aswf._live import BLOCK_ROWS, open_snapshot
from awf.model.spectrogram import Calibration, Spectrogram

# Константы
_SENTINEL_END = -(1 << 63)  # нет метки времени
_TAG_GPS = 1
_TAG_DOSE = 2
_TAG_SENSOR6 = 6
_TAG_REALTIME = 7
_TAG_CALIB = 9  # тег калибровки в fields (снимается при рескейле)


def is_aswf7(path: str | Path) -> bool:
    """Оба формата обслуживает один SDK. Имя функции оставлено для совместимости."""
    try:
        with open(path, "rb") as f:
            return f.read(4) in (b"ASW7", b"ASW8")
    except (OSError, IOError):
        return False


class _PreviewReader(AswfReader):
    """SDK 8 проверяет маску 31 внутри конструктора, до появления count."""

    def __init__(self, path, preview, cancelled, *, recover=False):
        self._preview = preview
        self._cancelled = cancelled
        if recover:
            # open_live создаёт объект через __new__ в обход __init__.
            # Передаём флаг отмены до первой строки восстановительного прохода.
            if cancelled and cancelled():
                raise InterruptedError
            self.file = open(path, "rb")
            try:
                open_snapshot(self, strict=False)
            except BaseException:
                self.close()
                raise
        else:
            try:
                super().__init__(path)
            finally:
                self._preview = None

    def _at(self, offset, size):
        if self._cancelled and self._cancelled():
            raise InterruptedError
        return super()._at(offset, size)

    def _decode(self, i, raw, materialize=True):
        if self._cancelled and self._cancelled():
            raise InterruptedError
        row = super()._decode(i, raw, materialize)
        if self._preview and self.mask == 31 and self.channels > 1 and row is not None:
            self._preview.confirm(i)
            self._preview.append(row, defer=True)
        return row


class _Preview:
    """Временная карта физических строк. Никогда не становится Spectrogram."""

    LIMIT = 256

    def __init__(self, emit):
        self.emit = emit
        self.rows = []
        self.step = 1
        self.grid = None
        self.pending = None
        self.checked = set()
        self.bad = set()

    def line(self, row):
        key = (len(row.counts), tuple(row.calibration))
        if self.grid is None:
            self.grid = key
        if self.grid != key:
            raise ValueError("Mixed preview grids")
        # Последний канал АЦП скрыт и в основном представлении.
        data = np.asarray(row.counts[:-1], dtype=np.uint32)
        if data.size > 1024:
            data = np.maximum.reduceat(data, np.arange(0, data.size, math.ceil(data.size / 1024)))
        return data

    def confirm(self, count):
        # В маске 31 SDK декодирует и неполный хвост с достроенной CRC.
        # Только переход к следующей строке или итоговый count подтверждает кадр.
        if self.pending is not None and self.pending[1] <= count:
            frame, self.pending = self.pending, None
            self.emit(*frame)

    def append(self, row, *, defer=False):
        if row.index % self.step or self.emit is None:
            return
        try:
            line = self.line(row)
        except ValueError:
            self.emit = None
            return
        if not line.size or (self.rows and line.shape != self.rows[0].shape):
            self.emit = None  # несовместимые сетки разбирает основной загрузчик
            return
        self.rows.append(line)
        if len(self.rows) == self.LIMIT:
            frame = (np.stack(self.rows), row.index + 1, False)
            if defer:
                self.pending = frame
            else:
                self.emit(*frame)
            self.rows = self.rows[::2]
            self.step *= 2

    def indexed(self, reader):
        if reader.channels < 2 or reader.count <= self.LIMIT or getattr(reader, "_live_reader", False):
            return
        positions = np.linspace(0, reader.count - 1, self.LIMIT, dtype=np.int64)
        try:
            lines = []
            for index in positions:
                i = int(index)
                try:
                    row = reader.read_row(i)
                except AswfError as error:
                    if str(error) == f"row CRC {i}":
                        self.bad.add(i)
                    return
                self.checked.add(i)
                lines.append(self.line(row))
            image = np.stack(lines)
        except InterruptedError:
            raise
        except (ValueError, IndexError, OSError):
            return  # штатный проход даст точную диагностику и номер первой ошибки
        if image.size:
            self.emit(image, reader.count, True)


def _open(path: str | Path, notes: list[str], preview=None, cancelled=None, recovery=None) -> AswfReader:
    """Открыть файл; при ошибке — live-режим с заметкой."""
    try:
        return _PreviewReader(path, preview, cancelled) if preview or cancelled else AswfReader(path)
    except AswfError as e:
        try:
            reader = (_PreviewReader(path, None, cancelled, recover=True)
                      if cancelled else AswfReader.open_live(path))
        except AswfError as live_error:
            # В последнем блоке live-записи SDK проверяет CRC до read_all.
            index = str(live_error).removeprefix("row CRC ")
            if index.isdecimal() and str(live_error).startswith("row CRC "):
                raise ValueError(f"Строка {int(index) + 1} повреждена (CRC32).") from live_error
            if str(live_error) == "live profile":
                raise e from None
            raise
        if reader.mask == 31 and recovery is not None:
            # SDK 8.0.0 останавливается на первой ошибке. count — длина
            # доступного префикса, полное число строк в повреждённом файле неизвестно.
            recovery["reason"] = str(e)
            recovery["crc"] = reader.has_ambiguous_tail and str(e) == f"row CRC {reader.count}"
        else:
            notes.append(f"Запись не завершена или файл повреждён: показаны только целые строки ({e})")
        return reader


def _history_tag(reader) -> int:
    """Номер поля с часами и датчиками строк, перенесённых BecqMoni из v6 (те же 20 байт, что TLV 6)."""
    fields = reader.metadata.get("fields") or {}
    for key, name in fields.items():
        if name == "org.becqmoni.aswf6.clock_sensors.v1":
            return int(key)
    return _TAG_SENSOR6
# Переменная: порог количества ячеек (строки × каналы), при превышении файла читают как сжатый обзор
OVERVIEW_CELLS = 1 << 25


def row_block(sg) -> int:
    """Размер блока строк в обзоре (1 — полное разрешение)."""
    return int(getattr(sg, "row_block", 1) or 1)


def _flush(ov, b, acc):
    """Записать накопленную строку acc в строку b обзора ov."""
    if int(acc.max()) > 0xFFFFFFFF and ov.dtype == np.uint32:
        ov = ov.astype(np.uint64)
    ov[b] = acc
    return ov


def _block_reduce(values, starts):
    """Сумма по блокам."""
    return np.add.reduceat(np.asarray(values, dtype=np.float64), starts)


def _block_mean(values, starts):
    """Среднее по блокам; NaN там, где все значения NaN."""
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(arr)
    s = np.add.reduceat(np.where(ok, arr, 0.0), starts)
    c = np.add.reduceat(ok.astype(np.int64), starts)
    out = np.full(len(starts), np.nan)
    np.divide(s, c, out=out, where=c > 0)
    return out


def _guarded_rows(reader, state: dict):
    """Строки read_all; на повреждённой строке (CRC32 и др.) — остановка с номером строки вместо исключения."""
    state["physical"] = 0   # прочитано и проверено физических строк
    try:
        for row in reader.read_all():
            state["physical"] += 1
            yield row
    except AswfError as e:
        state["error"] = (state["physical"], str(e))

def load_aswf7(path: str | Path, *, max_slices: int | None = None, overview: bool = True, progress=None, preview=None, cancelled=None, grid_key=None, separate_grids=False) -> Spectrogram:
    """Прочитать ASWF v7/v8 в объект Spectrogram; длинный файл — сжатым по времени обзором."""
    path = Path(path)
    notes: list[str] = []
    if max_slices is not None and max_slices <= 0:
        raise ValueError("Число срезов должно быть положительным.")
    if cancelled and cancelled():
        raise InterruptedError
    sample = _Preview(preview) if preview and max_slices is None and grid_key is None else None
    before = path.stat()
    recovery = {}
    reader = _open(path, notes, sample, cancelled, recovery)
    incomplete = bool(notes or recovery)

    counts_list: list[np.ndarray] = []
    live_arr: list[float] = []
    real_arr: list[float] = []
    end_ticks_list: list[int] = []
    temp_list: list[float | None] = []
    dose_list: list[float | None] = []
    lat_list: list[float | None] = []
    lon_list: list[float | None] = []
    seen_pairs: set[tuple[int, int]] = set()
    had_dupes = False
    calibration_coeffs: list[float] | None = None
    had_multi_calib = False

    history_tag = _history_tag(reader)
    total = reader.count
    channels = reader.channels
    grids = {}
    selected = grid_key
    block = 1
    ov = acc = None
    gap = 0.
    gaps = []
    phys: list[int] = []
    row_max = 0
    crc_state: dict = {}   # итог проверки CRC32 строк при чтении
    with reader:
        if sample:
            sample.confirm(reader.count)
            sample.indexed(reader)
        if cancelled and cancelled():
            raise InterruptedError
        fingerprint = _fingerprint(path, cancelled)
        progressive = sample and getattr(reader, "_live_reader", False) and reader.mask != 31
        for row in _guarded_rows(reader, crc_state):
            if cancelled and cancelled():
                raise InterruptedError
            if progressive:
                sample.append(row)

            # Дедупликация
            pair = (row.session, row.sequence)
            if pair in seen_pairs:
                had_dupes = True
                continue
            seen_pairs.add(pair)

            if progress is not None and (row.index + 1) % 4096 == 0:
                progress(row.index + 1, total)
            d = row.duration_us / 1e6
            real_val = d
            for tag, data in (row.fields or {}).items():
                if (tag & 0x7FFF) == _TAG_REALTIME and len(data) == 8:
                    real_val = struct.unpack("<Q", data)[0] / 1e6
                    break
            # В интерфейсе обе версии позволяют выбрать сетку. Для прямых
            # вызовов старого API v7 сохраняем прежнюю обработку шкал.
            if reader.major == 8 or separate_grids or grid_key is not None:
                key = (len(row.counts), tuple(row.calibration))
                grids[key] = grids.get(key, 0) + 1
                if selected is None:
                    selected = key
                if key != selected:
                    gap += real_val
                    continue
            if not phys:
                channels = selected[0] if selected is not None else reader.channels
                if preview and channels < 2:
                    raise ValueError("Для отображения нужен хотя бы один канал помимо канала переполнения.")
                if overview and max_slices is None and total * channels > OVERVIEW_CELLS:
                    block = math.ceil(total / max(1, OVERVIEW_CELLS // channels))
                    ov = np.zeros((math.ceil(total / block), channels), dtype=np.uint32)
                    acc = np.zeros(channels, dtype=np.uint64)
            gaps.append(gap)
            gap = 0.
            arr = np.frombuffer(array.array("I", row.counts), dtype=np.uint32)
            if arr.shape[0] != channels:
                raise ValueError(
                    f"Строка {len(phys) + 1}: число каналов {arr.shape[0]} != {channels}"
                )
            kept = len(phys)
            phys.append(row.index)
            row_max = max(row_max, int(arr.max()))
            if block == 1:
                counts_list.append(arr)
            else:
                acc += arr
                if (kept + 1) % block == 0:
                    ov = _flush(ov, kept // block, acc)
                    acc[:] = 0
            live_arr.append(d)
            real_arr.append(real_val)
            end_ticks_list.append(row.end_ticks)

            # Датчики: температура
            t_val: float | None = None
            if row.temperature is not None and math.isfinite(row.temperature) and -273.15 <= row.temperature <= 1000:
                t_val = float(row.temperature)
            # Поле 2 — доза
            dose_val: float | None = None
            # Поле 1 — GPS
            lat_val: float | None = None
            lon_val: float | None = None
            # Поле 6 — комплексный (только перенос из ASWF 6)
            for tag, data in (row.fields or {}).items():
                t7 = tag & 0x7FFF
                if t7 == _TAG_GPS and len(data) == 16:
                    la, lo = struct.unpack("<dd", data)
                    if -90.0 <= la <= 90.0:
                        lat_val = la
                    if -180.0 <= lo <= 180.0:
                        lon_val = lo
                elif t7 == _TAG_DOSE and len(data) == 4:
                    dv = struct.unpack("<f", data)[0]
                    if math.isfinite(dv) and dv >= 0.0:
                        dose_val = dv
                elif t7 in (_TAG_SENSOR6, history_tag) and len(data) == 20:

                    _label, la6, lo6, do6, te6 = struct.unpack("<I4f", data)
                    if math.isfinite(la6) and -90.0 <= la6 <= 90.0 and lat_val is None:
                        lat_val = la6
                    if math.isfinite(lo6) and -180.0 <= lo6 <= 180.0 and lon_val is None:
                        lon_val = lo6
                    if math.isfinite(do6) and do6 >= 0.0 and dose_val is None:
                        dose_val = do6
                    if math.isfinite(te6) and -273.15 <= te6 <= 1000 and t_val is None:
                        t_val = te6

            temp_list.append(t_val)
            dose_list.append(dose_val)
            lat_list.append(lat_val)
            lon_list.append(lon_val)

            # Калибровка
            if len(row.calibration) >= 2:
                if calibration_coeffs is None:
                    calibration_coeffs = list(row.calibration)
                elif list(row.calibration) != calibration_coeffs:
                    had_multi_calib = True

            # Не запрашивать следующую строку за пределом выборки. На последней
            # физической строке дать read_all() выполнить финальные проверки SDK.
            if max_slices is not None and len(phys) >= max_slices and crc_state["physical"] < total:
                incomplete = True
                break

    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise ValueError("Файл изменился при чтении. Откройте его заново.")
    if block > 1 and len(phys) % block:
        ov = _flush(ov, len(phys) // block, acc)
    if had_dupes:
        notes.append("В файле обнаружены повторяющиеся пары (session, sequence); дубли пропущены")
    if had_multi_calib:
        notes.append("В файле несколько шкал энергии, на экране применена первая")

    # Отчёт целостности: CRC32 шапки проверен при открытии, CRC32 строк — при чтении каждой строки
    total_rows = None if recovery else reader.count
    checked = crc_state["physical"]
    if getattr(reader, "_live_reader", False):
        # SDK 8.0.0 open_snapshot: маска 31 проверяет весь доступный
        # префикс, остальные — последний блок контрольной точки и хвост.
        # Считаем объединение с проходом read_all без повторов.
        confirmed = reader.confirmed_row_count
        tail_start = (0 if reader.mask == 31 or not confirmed else
                      ((confirmed - 1) // BLOCK_ROWS) * BLOCK_ROWS)
        checked = reader.count - max(0, tail_start - checked)
    bad_rows: list[int] = []
    if recovery:
        prefix = f"Подтверждено строк: {reader.confirmed_row_count}, показано: {len(phys)}."
        if recovery["crc"]:
            # Строгое открытие уже проверило весь префикс, даже при max_slices.
            checked = reader.count
            bad_rows = [reader.count]
            notes.append(f"Файл повреждён внутри. Строка {reader.count + 1} повреждена (CRC32). {prefix}")
        elif reader.has_ambiguous_tail:
            notes.append(f"Файл повреждён внутри ({recovery['reason']}). {prefix}")
        else:
            notes.append(f"{prefix} Файл оборван, неполный хвост не показан (байт: {reader.incomplete_tail_bytes}).")
    if "error" in crc_state:
        bad_at, why = crc_state["error"]
        if bad_at >= reader.count:
            # Ошибка итоговой сверки SDK не относится к несуществующей следующей строке.
            raise ValueError(f"Итоговая проверка ASWF не пройдена ({why})")
        if why == "index CRC":
            raise ValueError("Ошибка контрольной суммы индекса ASWF (index CRC).")
        if why != f"row CRC {bad_at}":
            # Сбой структуры, декодирования либо согласованности данных
            # не доказывает повреждение CRC конкретной строки.
            raise ValueError(f"Проверка ASWF не пройдена ({why})")
        why = "CRC32"
        bad_rows = [bad_at]
        incomplete = True
        of_total = f" из {total_rows}" if total_rows is not None else ""
        notes.append(f"Строка {bad_at + 1}{of_total} повреждена ({why}).")
    if sample and (sample.checked or sample.bad):
        # Индексированная выборка могла зайти дальше первой ошибки read_all.
        # Храним только индексы выборки (до 256), основной проход — префикс.
        prefix_end = crc_state["physical"]
        if any(i < prefix_end for i in sample.bad) or sample.checked.intersection(bad_rows):
            raise ValueError("Результаты проверки строк изменились. Откройте файл заново.")
        checked += sum(i >= prefix_end for i in sample.checked)
        for i in sorted(sample.bad.difference(bad_rows)):
            notes.append(f"Строка {i + 1} из {reader.count} повреждена (CRC32).")
            bad_rows.append(i)
            incomplete = True
        bad_rows.sort()
    integrity = {
        "algo": "crc32", "status": "corrupt" if bad_rows else ("partial" if incomplete else "ok"),
        # checked и bad_rows — прежние успешные чтения и индексы с нуля.
        "checked": checked, "bad": len(bad_rows), "bad_rows": bad_rows,
        "attempted": checked + len(bad_rows),
        "bad_row_numbers": [i + 1 for i in bad_rows],
        "total": total_rows, "version": f"{reader.major}.{reader.minor}", "channels_in_file": channels,
    }
    if len(grids) > 1:
        integrity["grid_rows"] = len(phys)
    if not phys:
        if notes:
            raise ValueError("\n".join(notes))
        if grid_key is not None:
            raise ValueError("Для выбранной сетки нет строк.")
        raise ValueError("В файле нет ни одной строки")

    n = len(phys)
    if block == 1:
        counts = np.stack(counts_list, axis=0)
    else:
        counts = ov[: math.ceil(n / block)]
    if counts.max() <= 65535:
        counts = counts.astype(np.uint16)

    live_time_s = np.array(live_arr, dtype=np.float64)
    real_time_s = np.array(real_arr, dtype=np.float64)

    # --- Расчёт времени ---
    ends: list[float | None] = []
    for et in end_ticks_list:
        if et != _SENTINEL_END:
            ends.append(et / 1e7)
        else:
            ends.append(None)

    t0_iso: str | None = None
    if any(e is not None for e in ends):
        # Прямое заполнение (после известного)
        last = None
        for i in range(n):
            if ends[i] is not None:
                last = ends[i]
            elif last is not None:
                last = ends[i] = last + gaps[i] + real_time_s[i]
        # Обратное заполнение (в начале)
        nxt = None
        for i in range(n - 1, -1, -1):
            if ends[i] is not None:
                nxt = ends[i]
            elif nxt is not None and ends[i] is None:
                ends[i] = nxt - gaps[i + 1] - real_time_s[i + 1] if i + 1 < n else nxt
                nxt = ends[i]
        # Защита: если остались None (крайний случай) — 0
        for i in range(n):
            if ends[i] is None:
                ends[i] = 0.0

        starts = np.array([ends[i] - real_time_s[i] for i in range(n)])
        t0 = float(starts[0])
        time_offsets_s = starts - t0

        try:
            dt = datetime.fromtimestamp(t0, tz=timezone.utc)
            t0_iso = dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ").replace(".000000Z", "Z")
        except (OverflowError, OSError, ValueError):
            t0_iso = None
    else:
        # Накопленная сумма real_time с нуля
        time_offsets_s = np.zeros(n, dtype=np.float64)
        for i in range(1, n):
            time_offsets_s[i] = time_offsets_s[i - 1] + real_time_s[i - 1] + gaps[i]
        t0_iso = None

    # --- Датчики ---
    def _build_sensor(vals: list[float | None]) -> np.ndarray | None:
        arr = np.array([v if v is not None else np.nan for v in vals], dtype=np.float64)
        if np.all(np.isnan(arr)):
            return None
        return arr

    temperature_c = _build_sensor(temp_list)
    dose_rate_usv_h = _build_sensor(dose_list)
    lat_arr = _build_sensor(lat_list)
    lon_arr = _build_sensor(lon_list)
    gps_track = None
    if lat_arr is not None and lon_arr is not None:
        gps_track = np.column_stack([lat_arr, lon_arr])
    elif lat_arr is not None:
        gps_track = np.column_stack([lat_arr, np.full(n, np.nan)])
    elif lon_arr is not None:
        gps_track = np.column_stack([np.full(n, np.nan), lon_arr])

    # --- Калибровка ---
    if calibration_coeffs is None:
        calibration_coeffs = [0.0, 1.0]

    # --- Baseline ---
    baseline = np.asarray(reader.baseline) if reader.baseline is not None and (not selected or selected == (reader.channels, tuple(reader.grids[0].calibration))) else None

    row_index = None
    view_offsets, view_real, view_live = time_offsets_s, real_time_s, live_time_s
    view_temp, view_dose, view_gps = temperature_c, dose_rate_usv_h, gps_track
    if block > 1:
        # полные построчные величины — для дочитки участков; на экран — суммы и средние по блокам
        row_index = {
            "block": block, "count": n, "channels": channels, "row_max": row_max,
            "phys": np.asarray(phys, dtype=np.int64),
            "time_offsets_s": time_offsets_s, "real_time_s": real_time_s, "live_time_s": live_time_s,
            "temperature_c": temperature_c, "dose_rate_usv_h": dose_rate_usv_h, "gps_track": gps_track,
        }
        starts = np.arange(0, n, block)
        view_offsets = np.asarray(time_offsets_s, dtype=np.float64)[starts]
        view_real = _block_reduce(real_time_s, starts)
        view_live = _block_reduce(live_time_s, starts)
        view_temp = _block_mean(temperature_c, starts)
        view_dose = _block_mean(dose_rate_usv_h, starts)
        if gps_track is not None:
            view_gps = np.column_stack([_block_mean(gps_track[:, 0], starts),
                                        _block_mean(gps_track[:, 1], starts)])

    sg = Spectrogram(
        counts=counts,
        calibration=Calibration(calibration_coeffs),
        time_offsets_s=view_offsets,
        real_time_s=view_real,
        live_time_s=view_live,
        t0_iso=t0_iso,
        source_path=str(path),
        baseline=baseline,
        temperature_c=view_temp,
        dose_rate_usv_h=view_dose,
        integrity_report=integrity,
        gps_track=view_gps,
    )

    sg.grid_options = grids
    sg.grid_key = selected
    sg.load_notes = notes  # type: ignore[attr-defined]
    sg.source_calibration = list(calibration_coeffs)  # type: ignore[attr-defined]
    sg.source_fingerprint = fingerprint  # type: ignore[attr-defined]
    sg.source_incomplete = incomplete  # type: ignore[attr-defined]
    sg.row_block = block  # type: ignore[attr-defined]
    sg.row_count = n  # type: ignore[attr-defined]
    sg.row_range = (0, n)  # type: ignore[attr-defined]
    sg.row_index = row_index  # type: ignore[attr-defined]
    sg.row_max = row_max  # type: ignore[attr-defined]
    for note in notes:
        warnings.warn(note, stacklevel=2)

    return sg


def load_aswf7_range(overview, lo: int, hi: int, *, cancelled=None) -> Spectrogram:
    """Дочитать строки обзора [lo, hi) в полном разрешении из файла-источника."""
    idx = getattr(overview, "row_index", None)
    if idx is None:
        raise ValueError("Это не сжатый обзор")
    k, n, ch = idx["block"], idx["count"], idx["channels"]
    a = max(0, int(lo) * k)
    b = min(n, int(hi) * k)
    if a >= b:
        raise ValueError("Пустой участок")
    if (b - a) * ch > OVERVIEW_CELLS:
        raise ValueError("Участок длиннее предела полного разрешения, приблизьте сильнее")
    path = Path(overview.source_path)
    if not path.exists() or _fingerprint(path, cancelled) != overview.source_fingerprint:
        raise ValueError("Файл-источник изменён или удалён после открытия, откройте его заново.")
    phys = idx["phys"][a:b]
    wanted = set(phys.tolist())
    out = np.zeros((b - a, ch), dtype=np.uint32)
    j = 0
    with _open(path, [], cancelled=cancelled) as reader:
        for row in reader.iter_slice(int(phys[0]), int(phys[-1]) + 1):
            if cancelled and cancelled():
                raise InterruptedError
            if row.index not in wanted:
                continue
            arr = np.frombuffer(array.array("I", row.counts), dtype=np.uint32)
            if arr.shape[0] != ch:
                raise ValueError(f"Строка {a + j + 1}: число каналов {arr.shape[0]} != {ch}")
            out[j] = arr
            j += 1
    if j != b - a:
        raise ValueError("Прочитаны не все строки участка")
    counts = out.astype(np.uint16) if idx["row_max"] <= 65535 else out
    _tc = idx["temperature_c"]
    _temperature_c = None if _tc is None else _tc[a:b]
    _dr = idx["dose_rate_usv_h"]
    _dose_rate = None if _dr is None else _dr[a:b]
    _gp = idx["gps_track"]
    _gps = None if _gp is None else _gp[a:b]
    sg = Spectrogram(
        counts=counts,
        calibration=overview.calibration,
        time_offsets_s=idx["time_offsets_s"][a:b],
        real_time_s=idx["real_time_s"][a:b],
        live_time_s=idx["live_time_s"][a:b],
        t0_iso=overview.t0_iso,
        source_path=overview.source_path,
        baseline=overview.baseline,
        temperature_c=_temperature_c,
        dose_rate_usv_h=_dose_rate,
        integrity_report=getattr(overview, "integrity_report", None),
        gps_track=_gps,
    )
    sg.load_notes = []  # type: ignore[attr-defined]
    sg.source_calibration = list(overview.source_calibration)  # type: ignore[attr-defined]
    sg.source_fingerprint = overview.source_fingerprint  # type: ignore[attr-defined]
    sg.source_incomplete = overview.source_incomplete  # type: ignore[attr-defined]
    sg.row_block = 1  # type: ignore[attr-defined]
    sg.row_count = n  # type: ignore[attr-defined]
    sg.grid_key = getattr(overview, "grid_key", None)
    sg.grid_options = getattr(overview, "grid_options", {})
    sg.row_range = (a, b)  # type: ignore[attr-defined]
    sg.row_index = None  # type: ignore[attr-defined]
    sg.row_max = idx["row_max"]  # type: ignore[attr-defined]
    return sg

def _atomic(path: Path, fn) -> Path:
    """Атомарная запись: fn(tmp) → os.replace(tmp, path)."""
    # SDK и копирование открывают файл исключительно для создания (xb).
    # Не трогаем ранее существовавшие файлы, даже при совпадении имён.
    tmp = path.with_name(f".awf-{uuid4().hex}.tmp")
    # SDK может отказать до открытия файла. По одному только имени
    # нельзя доказать, что оставшийся после ошибки файл создали мы.
    fn(tmp)
    os.replace(tmp, path)
    return path


def _parse_t0(t0_iso: str | None) -> float | None:
    """Разобрать ISO-время в timestamp (секунды от epoch)."""
    if not t0_iso:
        return None
    try:
        dt = datetime.fromisoformat(t0_iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return None


def _fingerprint(path, cancelled=None) -> str:
    """SHA-256 всего файла. При отмене частичный хеш не возвращается."""
    with open(path, "rb") as f:
        if cancelled is None:
            return hashlib.file_digest(f, "sha256").hexdigest()
        digest = hashlib.sha256()
        while True:
            if cancelled():
                raise InterruptedError
            block = f.read(256 * 1024)
            if not block:
                if cancelled():
                    raise InterruptedError
                return digest.hexdigest()
            digest.update(block)


def save_aswf7(path: str | Path, spectrogram: Spectrogram) -> Path:
    """Сохранить спектрограмму с версией исходного ASWF v7/v8, сверяя целостность источника."""
    path = Path(path)
    src = Path(spectrogram.source_path) if spectrogram.source_path else None
    same = src is not None and path.exists() and src.exists() and os.path.samefile(path, src)
    new = [float(c) for c in spectrogram.calibration.coeffs]
    opened = getattr(spectrogram, "source_fingerprint", None)
    if opened is None:
        # источник не v7/v8: пишем из памяти
        if same:
            _check_legacy_overwrite(src, spectrogram)
        write_aswf7(path, spectrogram)
    else:
        if src is None or not src.exists() or _fingerprint(src) != opened:
            raise ValueError("Файл-источник изменён или удалён после открытия, откройте его заново. Ничего не записано.")
        old = list(spectrogram.source_calibration)
        if new == old:
            def copy_source(tmp):
                with tmp.open("xb") as output, src.open("rb") as source:
                    shutil.copyfileobj(source, output)
            _atomic(path, copy_source)
        else:
            if same and getattr(spectrogram, "source_incomplete", False):
                raise ValueError("Источник не завершён или повреждён: запись новой шкалы поверх него отбросила бы хвост. Сохраните под другим именем.")
            selected = getattr(spectrogram, "grid_key", None)
            if selected and (selected[0], tuple(new)) in getattr(spectrogram, "grid_options", {}):
                raise ValueError(_GRID_COLLISION)
            _atomic(path, lambda tmp: _rescale(src, tmp, old, new, selected))
    if same:
        # на диске теперь новое содержимое: следующее сохранение сравнивать с ним
        if getattr(spectrogram, "grid_key", None) and old != new:
            previous = spectrogram.grid_key
            spectrogram.grid_key = (previous[0], tuple(new))
            options = getattr(spectrogram, "grid_options", {})
            if previous in options:
                options[spectrogram.grid_key] = options.pop(previous)
        spectrogram.source_calibration = new
        spectrogram.source_fingerprint = _fingerprint(path)
    return path


def _check_legacy_overwrite(src: Path, spectrogram: Spectrogram) -> None:
    """Отказ писать поверх старого .aswf, изменённого после открытия или повреждённого."""
    opened = getattr(spectrogram, "legacy_fingerprint", None)
    report = getattr(spectrogram, "integrity_report", None) or {}
    if opened is not None and _fingerprint(src) != opened:
        reason = "изменён после открытия"
    elif report.get("status") == "corrupt" or report.get("hdr_crc_ok") is False:
        reason = "содержит повреждённые строки или шапку"
    else:
        return
    raise ValueError(f"Файл-источник {reason}: поверх него не пишем. Сохраните под другим именем. Ничего не записано.")


def _replaced(calibration, old: list[float]) -> bool:
    """Истина, если шкалу надо заменить на new (пустая или совпадает с old)."""
    return len(calibration) < 2 or list(calibration) == old


_GRID_COLLISION = "Эта калибровка уже используется другой сеткой с тем же числом каналов. Файл не изменён."


def _rescale(src: Path, dst: Path, old: list[float], new: list[float], grid_key=None) -> None:
    """Заменить только шкалу old на new; остальные шкалы и номера строк не трогать."""
    with _open(src, []) as reader:
        meta = dict(reader.metadata)
        meta.pop("segment", None)
        def matches(n, coeff):
            if grid_key is not None:
                return (n, tuple(coeff)) == grid_key
            return _replaced(coeff, old)

        if matches(reader.channels, reader.grids[0].calibration):
            meta["calibration"] = new
        # шкалы прочих сеток
        if "grids" in meta:
            meta["grids"] = {
                key: (
                    dict(desc, calibration=new)
                    if matches(reader.grids[int(key)].channels, reader.grids[int(key)].calibration)
                    else desc
                )
                for key, desc in meta["grids"].items()
            }
        writer = AswfWriter(
            dst,
            reader.channels,
            metadata=meta,
            baseline=None if reader.baseline is None else list(reader.baseline),
            baseline_type=reader.baseline_type or 1,
            minor=1, major=reader.major,
        )
        with writer:
            seen = set()
            for row in reader.read_all():
                # пропустить повторную пару (session, sequence)
                pair = (row.session, row.sequence)
                if pair in seen:
                    continue
                seen.add(pair)
                # В ограниченной загрузке часть сеток могла не попасть в grid_options.
                if grid_key and (len(row.counts), tuple(row.calibration)) == (grid_key[0], tuple(new)):
                    raise ValueError(_GRID_COLLISION)
                if row.grid == 255 and matches(len(row.counts), row.calibration):
                    # шкала записана в самой строке (тег 9): писатель соберёт поле заново
                    row.fields = {t: d for t, d in row.fields.items() if (t & 0x7FFF) != _TAG_CALIB}
                    row.calibration = tuple(new)
                elif row.grid != 255:
                    # шкалу задаёт сетка, в строке её не оставляем
                    row.calibration = ()
                row.index = None
                row.code = None
                writer.write(row)


def write_aswf7(path: str | Path, spectrogram: Spectrogram) -> Path:
    """Записать Spectrogram в ASWF v7 с нуля."""
    path = Path(path)

    if row_block(spectrogram) > 1:
        raise ValueError("Сжатый обзор не записывается: на диск идут только исходные строки. Ничего не записано.")
    counts = np.asarray(spectrogram.counts)
    n, channels = counts.shape

    # Проверка целочисленности и диапазона
    if counts.dtype.kind == "f":
        if not np.allclose(counts, np.floor(counts)):
            raise ValueError("Значения counts не являются целыми числами")
    if counts.min() < 0 or counts.max() > 0xFFFFFFFF:
        raise ValueError("Значения counts вне диапазона 0..2**32-1")
    counts_int = counts.astype(np.uint32)

    # Калибровка
    calib_list = [float(c) for c in spectrogram.calibration.coeffs]

    metadata = {"title": path.stem}

    # Baseline
    baseline_list = None
    baseline_type = 1
    bl = spectrogram.baseline
    if bl is not None:
        bl_arr = np.asarray(bl)
        if bl_arr.shape[0] == channels and np.all(bl_arr >= 0):
            if np.allclose(bl_arr, np.floor(bl_arr)):
                baseline_list = [int(v) for v in bl_arr]
                baseline_type = 1
            else:
                baseline_list = [float(v) for v in bl_arr]
                baseline_type = 2
        # Иначе — не передаём

    t0 = _parse_t0(spectrogram.t0_iso)
    live_time_s = np.asarray(spectrogram.live_time_s, dtype=np.float64)
    real_time_s = np.asarray(spectrogram.real_time_s, dtype=np.float64)
    time_offsets_s = np.asarray(spectrogram.time_offsets_s, dtype=np.float64)
    temperature_c = spectrogram.temperature_c
    dose_rate_usv_h = spectrogram.dose_rate_usv_h
    gps_track = spectrogram.gps_track

    def _write(tmp: Path) -> None:
        kwargs_writer: dict = {
            "channels": channels,
            "calibration": calib_list,
            "metadata": metadata,
        }
        if baseline_list is not None:
            kwargs_writer["baseline"] = baseline_list
            kwargs_writer["baseline_type"] = baseline_type
        else:
            kwargs_writer["baseline"] = None

        with AswfWriter(tmp, **kwargs_writer) as writer:
            for i in range(n):
                live = float(live_time_s[i]) if math.isfinite(live_time_s[i]) and live_time_s[i] >= 0 else 0.0
                known = math.isfinite(real_time_s[i]) and real_time_s[i] >= 0
                real = float(real_time_s[i]) if known else live   # неизвестное: поле 7 не пишем, не 0
                duration_us = round(live * 1e6)

                # Поля
                fields: dict[int, bytes] = {}
                if real != live:
                    fields[7] = struct.pack("<Q", round(real * 1e6))

                # Поле 2 — доза
                if dose_rate_usv_h is not None:
                    dv = dose_rate_usv_h[i]
                    if math.isfinite(dv) and dv >= 0.0:
                        fields[2] = struct.pack("<f", dv)

                # Поле 1 — GPS
                if gps_track is not None:
                    la = gps_track[i, 0]
                    lo = gps_track[i, 1]
                    if math.isfinite(la) and math.isfinite(lo) and -90 <= la <= 90 and -180 <= lo <= 180:
                        fields[1] = struct.pack("<dd", la, lo)

                # end_ticks
                end_ticks = None
                if t0 is not None and math.isfinite(time_offsets_s[i]):
                    end_ticks = round((t0 + time_offsets_s[i] + real) * 1e7)

                # Temperature
                temp = None
                if temperature_c is not None:
                    tv = temperature_c[i]
                    if math.isfinite(tv) and -273.15 <= tv <= 1000.0:
                        temp = float(tv)

                # Собираем kwargs для write
                w_kwargs: dict = {"counts_list_of_int": counts_int[i].tolist(), "duration_us": duration_us}
                if end_ticks is not None:
                    w_kwargs["end_ticks"] = end_ticks
                if temp is not None:
                    w_kwargs["temperature"] = temp
                if fields:
                    w_kwargs["fields"] = fields

                writer.write(w_kwargs.pop("counts_list_of_int"), **w_kwargs)

    return _atomic(path, _write)


class Aswf7LiveWriter:
    """Живой (incremental) писатель ASWF v7."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        started_at: float,
        channels: int,
        baseline=None,
        calibration=None,
    ) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        dt = datetime.fromtimestamp(started_at)
        base_name = dt.strftime("live_%Y%m%d_%H%M%S")
        name = f"{base_name}.aswf"
        suffix = 2
        while (out_dir / name).exists():
            name = f"{base_name}_{suffix}.aswf"
            suffix += 1

        self._path = out_dir / name
        self._title = self._path.stem
        self._row_count = 0

        cal = list(calibration) if calibration else [0.0, 1.0]
        self._writer = AswfWriter.create_live(
            self._path,
            channels,
            calibration=cal,
            metadata={"title": self._title},
            baseline=baseline,
        )
        self._closed = False
        self._failed = False

    @property
    def path(self) -> Path:
        """Путь к создаваемому файлу."""
        return self._path

    def write_row(self, counts: list[int] | np.ndarray, dur_sec: float, end_time: float) -> None:
        """Записать одну строку (без temperature и fields)."""
        duration_us = max(1, int(dur_sec)) * 1_000_000
        end_ticks = round(end_time * 1e7)
        try:
            self._writer.write(
                [int(c) for c in counts],
                duration_us=duration_us,
                end_ticks=end_ticks,
            )
        except Exception:
            self._failed = True
            raise
        self._row_count += 1

    def close(self) -> None:
        """Завершить запись; повторный вызов безопасен."""
        if self._closed:
            return
        self._closed = True
        try:
            self._writer.complete()
        except Exception:
            try:
                self._writer.abort()          # освободить дескриптор и блокировку
            except OSError:
                pass
            if not self._failed:              # иначе настоящая причина уже ушла из write_row
                raise
        finally:
            if self._row_count == 0 and self._path.exists():
                self._path.unlink()
