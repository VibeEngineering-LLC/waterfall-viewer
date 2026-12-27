"""
Модуль для работы с waterfall-спектрограммами гамма-спектрометра.
Содержит классы Calibration и Spectrogram для численных операций над данными.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Union, Tuple, Optional


@dataclass(frozen=True)
class Calibration:
    coeffs: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "coeffs", np.asarray(self.coeffs, dtype=np.float64).ravel())
        if self.coeffs.size == 0:
            raise ValueError("Calibration: пустые коэффициенты")

    def energy_of_channel(self, ch) -> np.ndarray | float:
        import numpy.polynomial.polynomial as P
        ch_arr = np.asarray(ch, dtype=np.float64)
        result = P.polyval(ch_arr, self.coeffs)
        if np.ndim(ch_arr) == 0:
            return float(result)
        return result

    def energies(self, n_channels: int) -> np.ndarray:
        if n_channels <= 0:
            raise ValueError("n_channels должен быть положительным")
        ch = np.arange(n_channels, dtype=np.float64)
        return self.energy_of_channel(ch)

    def channel_of_energy(self, energy, n_channels: int) -> np.ndarray | float:
        grid = self.energies(n_channels)
        mono = bool(np.all(np.diff(grid) >= 0))
        if not mono:
            order = np.argsort(grid)
            grid_sorted = grid[order]
        else:
            order = None
            grid_sorted = grid

        e = np.asarray(energy, dtype=np.float64)
        idx = np.searchsorted(grid_sorted, e)
        idx = np.clip(idx, 0, n_channels - 1).astype(np.int64)
        if order is not None:
            idx = order[idx]

        if np.ndim(e) == 0:
            return int(idx)
        return idx

    @classmethod
    def from_coeff_string(cls, text: str) -> "Calibration":
        if not text.strip():
            raise ValueError("Calibration.from_coeff_string: пустая строка")
        vals = [float(x) for x in text.split()]
        return cls(coeffs=np.asarray(vals, dtype=np.float64))


class Spectrogram:
    def __init__(self, *,
                 counts: np.ndarray,
                 calibration: Calibration,
                 time_offsets_s: np.ndarray,
                 real_time_s: np.ndarray,
                 live_time_s: np.ndarray,
                 t0_iso: str | None = None,
                 source_path: str | None = None,
                 baseline: np.ndarray | None = None,
                 dose_rate_usv_h: np.ndarray | None = None,
                 gps_track: np.ndarray | None = None,
                 temperature_c: np.ndarray | None = None,
                 integrity_report: dict | None = None,
                 time_gaps: list | None = None):
        if counts.ndim != 2:
            raise ValueError("counts должен быть двумерным массивом")
        n_slices, n_channels = counts.shape
        if n_slices < 1 or n_channels < 1:
            raise ValueError("n_slices и n_channels должны быть положительными")

        time_offsets_s = np.asarray(time_offsets_s, dtype=np.float64)
        real_time_s = np.asarray(real_time_s, dtype=np.float64)
        live_time_s = np.asarray(live_time_s, dtype=np.float64)

        if not (time_offsets_s.ndim == 1 and
                real_time_s.ndim == 1 and
                live_time_s.ndim == 1 and
                time_offsets_s.size == n_slices and
                real_time_s.size == n_slices and
                live_time_s.size == n_slices):
            raise ValueError("Временные массивы должны быть одномерными и иметь размерность n_slices")

        self.counts = counts
        self.calibration = calibration
        self.time_offsets_s = time_offsets_s
        self.real_time_s = real_time_s
        self.live_time_s = live_time_s
        self.t0_iso = t0_iso
        self.source_path = source_path
        self.baseline = baseline              # ASWF v3: кумулятивный спектр до сессии (uint32/int64)
        self.dose_rate_usv_h = dose_rate_usv_h  # ASWF v3: мощность дозы мкЗв/ч (float64, NaN=нет)
        self.gps_track = gps_track            # ASWF v3: (n_rows, 2) lat/lon float64 (NaN=нет)
        self.temperature_c = temperature_c    # ASWF v5 (#DATA-2): температура детектора °C (float64, NaN=нет)
        self.integrity_report = integrity_report  # ASWF v4 (#DATA-1): отчёт CRC32/целостности или None
        self.time_gaps = time_gaps            # #DATA-6: разрывы во времени (потерянные сегменты) или None
        self.row_valid = None                 # bool на срез: False — строка файла нечитаема, данных нет (None — все годны)

    @property
    def n_slices(self) -> int:
        return self.counts.shape[0]

    @property
    def n_channels(self) -> int:
        return self.counts.shape[1]

    def energies(self) -> np.ndarray:
        return self.calibration.energies(self.n_channels)

    def energy_spectrum(self, i: int) -> np.ndarray:
        if not (-self.n_slices <= i < self.n_slices):
            raise IndexError("Индекс времени вне диапазона")
        i = i % self.n_slices
        return self.counts[i]

    def channel_time_series(self, j: int) -> np.ndarray:
        if not (0 <= j < self.n_channels):
            raise IndexError("Индекс канала вне диапазона")
        return self.counts[:, j]

    def band_time_series(self, ch_lo: int, ch_hi: int) -> np.ndarray:
        lo, hi = sorted((ch_lo, ch_hi))
        lo = max(0, lo)
        hi = min(self.n_channels, hi)
        if hi <= lo:
            raise ValueError("Неверный диапазон каналов")
        return self.counts[:, lo:hi].sum(axis=1, dtype=np.int64)

    def energy_band_time_series(self, e_lo: float, e_hi: float) -> np.ndarray:
        lo_e, hi_e = sorted((e_lo, e_hi))
        ch_lo = int(self.calibration.channel_of_energy(lo_e, self.n_channels))
        ch_hi = int(self.calibration.channel_of_energy(hi_e, self.n_channels)) + 1
        return self.band_time_series(ch_lo, ch_hi)

    def sum_spectrum(self, t_lo: int | None = None, t_hi: int | None = None) -> np.ndarray:
        lo = 0 if t_lo is None else max(0, t_lo)
        hi = self.n_slices if t_hi is None else min(self.n_slices, t_hi)
        if hi <= lo:
            raise ValueError("Неверный диапазон времени")
        return self.counts[lo:hi, :].sum(axis=0, dtype=np.int64)

    def total_spectrum(self) -> np.ndarray:
        return self.sum_spectrum(None, None)

    def live_time_total(self, t_lo: int | None = None, t_hi: int | None = None) -> float:
        """Суммарное «живое время» (с) срезов окна [t_lo:t_hi] (Задача #44, делитель cps)."""
        lo = 0 if t_lo is None else max(0, t_lo)
        hi = self.n_slices if t_hi is None else min(self.n_slices, t_hi)
        return float(self.live_time_s[lo:hi].sum()) if hi > lo else 0.0

    def counts_in_unit(self, mode: str) -> np.ndarray:
        """Полноразмерная матрица в выбранных единицах (Задача #44): 'counts' -> отсчёты как есть,
        'cps' -> по-срезовая скорость counts[k]/live_time_s[k] (срез с live_time<=0 -> 0).
        Кешируется по mode (Задача P-2): self.counts не переприсваивается после __init__,
        поэтому один расчёт на объект достаточен — устраняет повторные float64-копии
        (~57 МБ на реальном файле) при нескольких вызовах за один rebuild."""
        cache = getattr(self, "_counts_in_unit_cache", None)
        if cache is None:
            cache = {}
            self._counts_in_unit_cache = cache
        cached = cache.get(mode)
        if cached is not None:
            return cached

        base = self.counts.astype(np.float64)
        if mode != "cps":
            result = base
        else:
            lt = np.asarray(self.live_time_s, dtype=np.float64)
            safe = np.where(lt > 0.0, lt, np.inf)   # деление на inf -> 0 для «мёртвых» срезов
            result = base / safe[:, None]

        cache[mode] = result
        return result

    def trimmed_channels(self, drop_last: int = 1) -> "Spectrogram":
        """Вернуть новую спектрограмму без последних drop_last каналов (Замечание IV-R5:
        последний канал АЦП содержит мусор — переполнение). Калибровка и временные оси не
        меняются (энергии каналов 0..n-1-drop_last те же). drop_last<=0 — вернуть self."""
        d = int(drop_last)
        if d <= 0:
            return self
        if self.n_channels - d < 1:
            raise ValueError("trimmed_channels: после обрезки не остаётся каналов")
        out = Spectrogram(
            counts=self.counts[:, :-d].copy(),
            calibration=self.calibration,
            time_offsets_s=self.time_offsets_s,
            real_time_s=self.real_time_s,
            live_time_s=self.live_time_s,
            t0_iso=self.t0_iso,
            source_path=self.source_path,
            baseline=self.baseline,
            dose_rate_usv_h=self.dose_rate_usv_h,
            gps_track=self.gps_track,
            temperature_c=self.temperature_c,
            integrity_report=self.integrity_report,
            time_gaps=self.time_gaps,          # #DATA-6: сохранить разрывы в обрезанной копии
        )
        out.row_valid = self.row_valid
        return out

    def roi_sum(self, t_lo: int, t_hi: int, ch_lo: int, ch_hi: int) -> int:
        lo, hi = sorted((t_lo, t_hi))
        ch_lo, ch_hi = sorted((ch_lo, ch_hi))
        lo = max(0, lo)
        hi = min(self.n_slices, hi)
        ch_lo = max(0, ch_lo)
        ch_hi = min(self.n_channels, ch_hi)
        if hi <= lo or ch_hi <= ch_lo:
            raise ValueError("Неверный диапазон выборки")
        return int(self.counts[lo:hi, ch_lo:ch_hi].sum(dtype=np.int64))

    def downsample(self, max_time: int, max_chan: int, method: str = "max",
                   data: np.ndarray | None = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # data=None -> прорежаем counts; иначе прорежаем переданную матрицу той же формы
        # (нужно для режима cps, Задача #44: прорежаем counts/live_time, а не counts).
        ns, ncyh = self.n_slices, self.n_channels
        nt = min(int(max_time), ns)
        nc = min(int(max_chan), ncyh)
        nt = max(1, nt)
        nc = max(1, nc)

        t_edges = np.unique(np.linspace(0, ns, nt + 1).astype(np.int64))
        ch_edges = np.unique(np.linspace(0, ncyh, nc + 1).astype(np.int64))

        t_starts = t_edges[:-1]
        ch_starts = ch_edges[:-1]

        src = self.counts if data is None else np.asarray(data)
        if src.shape != self.counts.shape:
            raise ValueError("downsample: data должен иметь форму counts")
        data = src.astype(np.float64, copy=False)

        if method == "max":
            red = np.maximum
        elif method in ("sum", "mean"):
            red = np.add
        else:
            raise ValueError("Метод должен быть 'max', 'sum' или 'mean'")

        step1 = red.reduceat(data, t_starts, axis=0)
        counts_ds = red.reduceat(step1, ch_starts, axis=1)
        if method == "mean":
            # Задача #UI-245: среднее по ячейкам блока. Границы блоков идут по linspace — блоки в 3 и 4
            # среза, в 15 и 16 каналов; голая сумма рисовала бы полосы от разного размера блока, а
            # максимум терял ~60% отсчётов на бедной статистике (3D-рельеф оператора: 40,5% от суммы).
            counts_ds = counts_ds / (np.diff(t_edges)[:, None] * np.diff(ch_edges)[None, :])

        t_off = self.time_offsets_s
        en = self.energies()

        t_centers = np.empty(len(t_starts), dtype=np.float64)
        ch_centers = np.empty(len(ch_starts), dtype=np.float64)

        for k in range(len(t_starts)):
            a = int(t_edges[k])
            b = int(t_edges[k + 1])
            if b > a:
                t_centers[k] = float(t_off[a:b].mean())
            else:
                t_centers[k] = float(t_off[min(a, ns - 1)])

        for k in range(len(ch_starts)):
            a = int(ch_edges[k])
            b = int(ch_edges[k + 1])
            if b > a:
                ch_centers[k] = float(en[a:b].mean())
            else:
                ch_centers[k] = float(en[min(a, ncyh - 1)])

        return counts_ds, t_centers, ch_centers
