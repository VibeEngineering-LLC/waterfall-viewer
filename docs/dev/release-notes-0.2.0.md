## Waterfall Viewer 0.2.0

- Добавлена поддержка ASWF v7 и v8. Большую запись можно увидеть до окончания полной проверки. Предпросмотр строится по выборке и может пропустить короткие события.
- Для записей с несколькими сетками можно выбрать число каналов и калибровку. «Сохранить как» сохраняет версию v7 или v8 исходника.
- Загрузку можно отменить во время проверки файла. При частичном чтении в отчёте указано число проверенных строк.

**Windows x64.** Распакуйте ZIP целиком и запустите `waterfall-viewer.exe`. Оставьте рядом папку `_internal`. Для проверки используйте копию записи.

### Лицензия

Начиная с 0.2.0 Waterfall Viewer распространяется под GNU GPL v2. Версии по 0.1.23 включительно выпущены под MIT.

Из [Am6er/BecqMoni](https://github.com/Am6er/BecqMoni) заимствован [ASWF Python SDK 8.0.0](https://github.com/Am6er/BecqMoni/tree/4f661fdadd985b20e1939a838ff0312b8927ef8b/aswf/sdk/python/aswf) под лицензией [GNU GPL v2](https://github.com/Am6er/BecqMoni/blob/4f661fdadd985b20e1939a838ff0312b8927ef8b/LICENSE). Все семь файлов SDK в `awf/_vendor/aswf/` включены без изменений. Для быстрого предпросмотра использован принцип выборки строк из [WaterfallOverview.cs](https://github.com/Am6er/BecqMoni/blob/4f661fdadd985b20e1939a838ff0312b8927ef8b/BecquerelMonitor/Waterfall/WaterfallOverview.cs). В Waterfall Viewer этот алгоритм реализован на Python и Qt.

## English

ASWF v7 and v8 support includes a sampled preview while verification continues, cancellation during hashing, a channel grid and calibration selector, and version-preserving Save As. A preview can miss short events. Wait for the integrity report before analysis.

**Windows x64.** Extract the entire ZIP and run `waterfall-viewer.exe` alongside `_internal`.

### License

Waterfall Viewer 0.2.0 is distributed under GNU GPL v2. Releases through 0.1.23 were published under MIT.

Waterfall Viewer includes the unmodified [ASWF Python SDK 8.0.0](https://github.com/Am6er/BecqMoni/tree/4f661fdadd985b20e1939a838ff0312b8927ef8b/aswf/sdk/python/aswf) from [Am6er/BecqMoni](https://github.com/Am6er/BecqMoni) under [GNU GPL v2](https://github.com/Am6er/BecqMoni/blob/4f661fdadd985b20e1939a838ff0312b8927ef8b/LICENSE). All seven SDK files are in `awf/_vendor/aswf/`. The fast preview uses the row sampling approach from [WaterfallOverview.cs](https://github.com/Am6er/BecqMoni/blob/4f661fdadd985b20e1939a838ff0312b8927ef8b/BecquerelMonitor/Waterfall/WaterfallOverview.cs), implemented here in Python and Qt.
