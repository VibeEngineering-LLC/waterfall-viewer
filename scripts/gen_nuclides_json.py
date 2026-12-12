"""Восстанавливает awf/data/nuclides.json из кэшированных CSV IAEA LiveChart (ENSDF)."""
from __future__ import annotations
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import json
from datetime import date

from fetch_missing_nuclides import (
    build_entry, _read_csv_rows, _f, _halflife_normal,
    _value_unit, METASTABLE, DATA, CAT_JSON, LIB_JSON,
    MIN_INTENSITY_PCT, MAX_LINES, THRESHOLD_SEC, _mass_number,
)
from awf.io.iaea_fetcher import fetch_iaea_gamma_lines

CHAINS: dict[str, list[str]] = {
    "Th-232": ["Th-232","Ra-228","Ac-228","Th-228","Ra-224","Rn-220","Pb-212","Bi-212","Tl-208"],
    "Th-228": ["Th-228","Ra-224","Rn-220","Pb-212","Bi-212","Tl-208"],
    "Ra-226": ["Ra-226","Rn-222","Pb-214","Bi-214","Pb-210"],
    "Ti-44": ["Ti-44","Sc-44"],
}
LEGACY = {"Am-241","Ba-133","Bi-207","Cd-109","Ce-139","Co-57","Co-60","Cs-134",
          "Cs-137","Eu-152","Eu-154","K-40","Mn-54","Na-22","Nb-94","Ra-226",
          "Th-228","Th-232","Ti-44","Y-88","Zn-65"}
_SRC = "IAEA LiveChart ENSDF (decay_rads, rad_types=g)"

def _tl208_factor() -> float:
    for row in _read_csv_rows("Bi-212"):
        if row["decay"] == "A":
            return float(row["decay_%"]) / 100.0
    raise SystemExit("Tl-208: альфа-ветвь Bi-212 не найдена")

def _xray_energies(member: str) -> set:
    """Строки ENSDF без уровня перехода: рентген и неразмещённые гамма (511 кэВ остаётся)."""
    return {float(r["energy"]) for r in _read_csv_rows(member)
            if not r["start_level_energy"].strip() and abs(float(r["energy"]) - 511.0) > 0.5}

def _build_chain(name: str, categories: dict) -> dict:
    members = CHAINS.get(name, [name])
    parent = members[0]
    sec, rv, ru = _halflife_normal(_read_csv_rows(parent))
    val, unit = _value_unit(sec, rv, ru)
    lines = []
    for m in members:
        f = _tl208_factor() if m == "Tl-208" else 1.0
        gamma = fetch_iaea_gamma_lines(m)
        xray = _xray_energies(m)
        for ln in gamma:
            ground = ln.parent_energy_keV is None or abs(ln.parent_energy_keV) <= 1e-3
            if ground and ln.energy_keV not in xray:
                lines.append({"energy": ln.energy_keV, "intensity": ln.intensity_pct * f,
                             "d_energy": ln.energy_uncertainty_keV,
                             "d_intensity": ln.intensity_uncertainty_pct * f if ln.intensity_uncertainty_pct is not None else None,
                             "line_type": "gamma"})
    lines.sort(key=lambda x: x["energy"])
    merged: list[dict] = []
    for ln in lines:
        if merged and abs(ln["energy"] - merged[-1]["energy"]) <= 0.1:
            m = merged[-1]; mi = m["intensity"]; m["intensity"] += ln["intensity"]
            if ln["intensity"] > mi:
                m["energy"], m["d_energy"], m["d_intensity"] = ln["energy"], ln["d_energy"], ln["d_intensity"]
        else:
            merged.append(ln)
    merged = [x for x in merged if x["intensity"] >= MIN_INTENSITY_PCT]
    merged.sort(key=lambda x: -x["intensity"]); merged = merged[:MAX_LINES + 10]
    merged.sort(key=lambda x: x["energy"])
    for ln in merged:
        ln["intensity"] = round(ln["intensity"], 6)
    return {"name": name, "half_life_value": val, "half_life_unit": unit, "gamma_constant": None,
            "atomic_mass": _mass_number(name), "category": categories.get(name, ""),
            "lifetime": "long" if sec >= THRESHOLD_SEC else "short", "lines": merged,
            "_source": _SRC + "; сумма по цепочке в вековом равновесии"}

def _apply_used(entry: dict) -> None:
    if entry["name"] in LEGACY:
        strong = any(ln["intensity"] >= 1.0 for ln in entry["lines"])
        for ln in entry["lines"]:
            ln["used"] = ln["intensity"] >= 1.0 if strong else True
    else:
        for ln in entry["lines"]:
            ln["used"] = True

def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    lib = json.loads(LIB_JSON.read_text(encoding="utf-8"))
    names = [n["name"] for n in lib["nuclides"]]
    categories = json.loads(CAT_JSON.read_text(encoding="utf-8"))["categories"]
    nuclides = []
    for name in names:
        if name in CHAINS or name in LEGACY:
            entry = _build_chain(name, categories)
            if name not in CHAINS:
                entry["_source"] = _SRC
        else:
            entry, status = build_entry(name, categories.get(name, ""))
            if entry is None:
                raise SystemExit(f"Не удалось: {name} ({status})")
            entry["_source"] = _SRC
        _apply_used(entry)
        nuclides.append(entry)
    line_count = sum(len(e["lines"]) for e in nuclides)
    out = {"_provenance": {"source": "IAEA LiveChart of Nuclides (ENSDF), decay_rads, rad_types=g",
                            "endpoint": "https://www-nds.iaea.org/relnsd/v1/data?fields=decay_rads&rad_types=g",
                            "fetch_date": date.today().isoformat(),
                            "note": "Линии и периоды полураспада из ENSDF; used=I>=1% для части нуклидов",
                            "categorized": True, "nuclide_count": len(nuclides), "line_count": line_count},
           "nuclides": nuclides}
    LIB_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    parts = [f"Нуклидов: {len(nuclides)}", f"Линий: {line_count}"]
    for cn in ("Th-232", "Ra-226", "Th-228", "Ti-44"):
        e = next(x for x in nuclides if x["name"] == cn)
        parts.append(f"{cn}: {len(e['lines'])}")
    print(" | ".join(parts))

if __name__ == "__main__":
    main()
