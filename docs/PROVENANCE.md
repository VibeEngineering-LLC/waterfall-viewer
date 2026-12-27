# Provenance of file formats and data / Происхождение сведений о форматах и данных

This file records how the knowledge about the formats and data used by Waterfall Viewer was obtained. / Здесь записано, откуда взяты сведения о форматах и данные.

| Format or data / Формат или данные | Code / Код | How obtained / Как получено |
|---|---|---|
| ASWF v7/v8 | `awf/_vendor/aswf/`, `awf/io/aswf7_io.py` | [ASWF Python SDK 8.0.0](https://github.com/Am6er/BecqMoni/tree/4f661fdadd985b20e1939a838ff0312b8927ef8b/aswf/sdk/python/aswf), [GNU GPL v2](https://github.com/Am6er/BecqMoni/blob/4f661fdadd985b20e1939a838ff0312b8927ef8b/LICENSE). Fast preview uses the sampling approach from [WaterfallOverview.cs](https://github.com/Am6er/BecqMoni/blob/4f661fdadd985b20e1939a838ff0312b8927ef8b/BecquerelMonitor/Waterfall/WaterfallOverview.cs) / Предпросмотр использует принцип выборки строк из BecqMoni. |
| ASWF (AtomSpectra waterfall) | `awf/io/aswf_loader.py`, `aswf_writer.py`, `aswf_single_writer.py` | Format of the open gateway project [atomspectra-waterfall-esp32](https://github.com/VibeEngineering-LLC/atomspectra-waterfall-esp32), checked on exported files / формат открытого проекта шлюза, проверен на файлах записи |
| ANSI N42.42 | `awf/io/n42_loader.py`, `n42_writer.py` | Standard ANSI N42.42-2012 / стандарт |
| `.rcspg` (RadiaCode spectrogram export) | `awf/io/rcspg_loader.py` | Observation of export files of the mobile app (iOS: JSON; Android: text) / наблюдение за файлами экспорта |
| AtomSpectra text spectrogram (`FORMAT: 3`) | `awf/io/asspg_loader.py` | Observation of text files exported by the mobile app / наблюдение за файлами экспорта |
| BecqMoni XML, binary LSRM `.spe` writer | `awf/io/becqmoni_loader.py`, `becqmoni_writer.py`, `spe_writer.py` | Ported from the SpectraVibe modules `becqmoni_xml.py` and `lsrm_spe.py`; BecqMoni is open source / перенесено из модулей SpectraVibe |
| Text `.spe` (`$DATA:` sections), CSV | `awf/io/spe_loader.py`, `csv_loader.py` | Plain text formats, read by observation of files / текстовые форматы |
| LSRM `.lib` and `.efr` files supplied by the user | `awf/io/nuclide_lib.py`, `awf/analysis/efficiency.py` | Observation of the files / наблюдение за файлами |
| Default efficiency points (Гамма-1С, 15 cm) | `awf/analysis/efficiency.py` | Efficiency points of the owner's own detector (owner's calibration) / точки эффективности собственного детектора Гамма-1С, калибровка владельца |
| Nuclide lines in `awf/data/nuclides.json` | `scripts/gen_nuclides_json.py` | Generated from IAEA LiveChart of Nuclides (ENSDF evaluated data); chain lines are summed in secular equilibrium / сгенерировано из данных ENSDF (IAEA LiveChart), линии цепочек просуммированы в вековом равновесии |
