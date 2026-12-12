# Provenance of file formats / Происхождение сведений о форматах

This file records how the knowledge about the file formats read and written by Waterfall Viewer was obtained. Where the source was not recorded, it says so.

Здесь записано, откуда взяты сведения о форматах, которые читает и пишет программа. Где источник не фиксировался, так и написано.

| Format / Формат | Code / Код | How obtained / Как получено |
|---|---|---|
| ASWF (AtomSpectra waterfall) | `awf/io/aswf_loader.py`, `aswf_writer.py`, `aswf_single_writer.py` | Format of the open gateway project [atomspectra-waterfall-esp32](https://github.com/VibeEngineering-LLC/atomspectra-waterfall-esp32) by the same organisation; checked on the author's own files / формат открытого проекта шлюза той же организации, проверен на собственных файлах |
| ANSI N42.42 | `awf/io/n42_loader.py`, `n42_writer.py` | Public standard ANSI N42.42-2012 / открытый стандарт |
| `.rcspg` (RadiaCode spectrogram export) | `awf/io/rcspg_loader.py` | Observation of the author's own export files (iOS: JSON; Android: tab-separated text) / наблюдение за собственными файлами экспорта |
| AtomSpectra text spectrogram (`FORMAT: 3`) | `awf/io/asspg_loader.py` | Observation of the text files exported by the mobile app / наблюдение за текстовыми файлами экспорта |
| BecqMoni XML | `awf/io/becqmoni_loader.py`, `becqmoni_writer.py` | Format of the open-source program BecqMoni (`FormatVersion=120920`) / формат открытой программы BecqMoni |
| LSRM SpectraLine `.spe` | `awf/io/spe_loader.py`, `spe_writer.py` | Source not recorded / источник не зафиксирован |

No manufacturer software was decompiled for this project's loaders, as far as the repository records show: a search of the repository for "decompil", "reverse" and their Russian equivalents finds no such record. / По записям репозитория декомпиляция программ производителей не применялась: поиск по словам «декомпил», «реверс», «reverse», «decompil» таких записей не находит.
