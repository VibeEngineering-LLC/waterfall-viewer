"""Задача #106: лёгкая i18n-подсистема для UI.

Стратегия: ключ перевода = русская строка. Если перевода нет — возвращаем
ru-text (graceful fallback). Это позволяет переводить интерфейс инкрементально:
обернул `tr("…")` — уже работает на русском, добавил в TRANSLATIONS[en] —
заработало на английском. При смене языка эмитим Qt-сигнал `signals.changed`,
панели слушают и пересоздают подписи через свои `retranslate_ui()` методы.

API:
  tr(ru)                  -> str           — перевод (или ru если нет)
  set_language(code)      -> None          — меняет язык и эмитит сигнал
  current_language()      -> "ru" | "en"
  signals.changed         -> QtCore.Signal(str)  — глобальный сигнал
  TRANSLATIONS[en][ru]    -> en перевод
"""
from __future__ import annotations
from PySide6 import QtCore

LANG_RU = "ru"
LANG_EN = "en"
SUPPORTED = (LANG_RU, LANG_EN)
DEFAULT = LANG_RU


class _Signals(QtCore.QObject):
    """Глобальный эмиттер: signals.changed.emit('ru'|'en')."""
    changed = QtCore.Signal(str)


signals = _Signals()
_state = {"lang": DEFAULT}


# Словарь переводов RU -> EN. Ключ = ru-строка, значение = en-строка.
# Покрытие наращивается инкрементально; ru-строки без записи в TRANSLATIONS[en]
# просто возвращаются как есть (видны на русском).
TRANSLATIONS: dict[str, dict[str, str]] = {
    LANG_EN: {
        # Главное меню
        "Файл": "File",
        "Открыть…": "Open…",
        "К обзору": "Back to overview",
        "Аналитика по срезам — только в полном разрешении: приблизьте карту.": "Per-slice analytics need full resolution: zoom into the map.",
        "Обзор, сжато по времени: 1 строка = {k} записей ({n} → {m}). Приблизьте карту — участок дочитается в полном разрешении.": "Overview, compressed in time: 1 row = {k} records ({n} → {m}). Zoom into the map to load the part at full resolution.",
        "Сегментация, аналитика срезов и транзиентные пики — только в полном разрешении.": "Segmentation, per-slice analytics and transient peaks need full resolution.",
        "Полное разрешение: записи {a}–{b} из {n}": "Full resolution: records {a}–{b} of {n}",
        "Дочитываю участок в полном разрешении…": "Loading the part at full resolution…",
        "Не удалось дочитать участок: ": "Could not load the part: ",
        "Только в полном разрешении: приблизьте карту, участок дочитается из файла.": "Full resolution only: zoom into the map, the part will be loaded from the file.",
        "Строк в файле": "Rows in file",
        "Каналов в файле": "Channels in file",
        "последний канал АЦП не показывается": "the last ADC channel is not shown",
        "из": "of",
        "Открыть": "Open",
        "Выход": "Quit",
        # Задачи #216/#217: сохранить как / экспорт спектра
        "Сохранить как…": "Save As…",
        "Сохранить как": "Save As",
        "Заменить существующий файл?": "Replace the existing file?",
        "Сохранено: ": "Saved: ",
        "Ошибка сохранения: ": "Save error: ",
        "Сначала откройте файл спектрограммы.": "Open a spectrogram file first.",
        "Экспорт спектра…": "Export Spectrum…",
        "Экспорт спектра": "Export Spectrum",
        "Экспортировать выделенный участок": "Export selected interval",
        "Экспорт: ": "Exported: ",
        "Ошибка экспорта: ": "Export error: ",
        "Пока было открыто окно, загрузился другой файл. Действие не выполнено, повторите его.":
            "Another file finished loading while the window was open. Nothing was done; please repeat the action.",
        "Изотопы": "Isotopes",
        "Анализ": "Analysis",
        "Инструменты": "Tools",
        "Вид": "View",                    # #MENU-2: новое верхнее меню (замена «Инструменты»)
        "Сервис": "Service",
        "Помощь": "Help",
        "Справка": "Help",                # #MENU-2: новое верхнее меню (замена «Помощь»)
        "О программе": "About",
        "Фон": "Background",              # #MENU-3: подменю «Анализ»
        "Пики": "Peaks",                  # #MENU-3
        "Эффективность": "Efficiency",    # #MENU-3
        "Библиотека нуклидов": "Nuclide library",   # #MENU-2: перенос из «Изотопы»
        "Идентификация по найденным пикам": "Identification by found peaks",
        # Задача #182: пункты внутри меню «Помощь» и «О программе»
        "Справка…": "Help…",
        "О программе…": "About…",
        # Задача #183: диалоги help/about — кнопка «Закрыть», плейсхолдер для отсутствующей версии
        "Закрыть": "Close",
        "н/д": "n/a",
        # Задача #200: проверка обновлений в «О программе»
        "Проверить обновления": "Check for updates",
        "Проверка обновлений": "Update check",
        "Ошибка при проверке обновлений:": "Error checking for updates:",
        "Нет новых версий. Установлена последняя: {ver}": "No updates available. You have the latest: {ver}",
        "Доступна новая версия: {latest}. Установлена: {current}.": "New version available: {latest}. Installed: {current}.",
        "Скачать": "Download",
        "— наполняется позже —": "— coming later —",
        "Окно изотопов (нуклиды)": "Isotopes (nuclides) window",
        # Задача #115: меню «Инструменты» — окна-доки
        "Срезы / Сечения / Выборки": "Slices / Sections / Samples",
        "Сечения (3D)": "Sections (3D)",
        "Регулировки отображения": "Display adjustments",
        # Меню «Анализ»
        "Выбор фона…": "Select background…",
        "Наложение фона": "Overlay background",
        # Задача #142: тумблеры видимости элементов наложения (тулбар «Вид»)
        "Простыня фона": "Background sheet",
        "Фон среза": "Slice background",
        # Задача #143: тумблер видимости основного 3D-рельефа (тулбар «Вид»)
        "Простыня образца": "Sample sheet",
        # Задача #145: подписи комбобоксов стиля простыней (тулбар «Вид»)
        "  Стиль обр.: ": "  Sample style: ",
        "  Стиль фона: ": "  Bg style: ",
        "Вычет фона": "Subtract background",
        "Мощность дозы (RadiaCode)": "Dose rate (RadiaCode)",
        "Калибровка дозы доступна только для RadiaCode (.rcspg)":
            "Dose calibration is only available for RadiaCode (.rcspg)",
        # Задача #110: поиск фотопиков на 3D-спектрограмме
        "Поиск пиков": "Peak search",
        "Отметить найденные фотопики на 3D-спектрограмме":
            "Mark detected photopeaks on the 3D spectrogram",
        # Задача #111: панель «Найденные пики» и её строки
        "Найденные пики": "Found peaks",
        "Порог значимости, σ": "Significance threshold, σ",
        "Найдено: ": "Found: ",
        # Задача #124: заголовок колонки чекбокса видимости гребня пика
        "Показать": "Show",
        "Энергия, кэВ": "Energy, keV",
        "Канал": "Channel",
        "Значимость": "Significance",
        "FWHM": "FWHM",
        # Задача #123: единицы Высоты/Площади (отсчёты) + метка окна поиска.
        # Задача #CI-1: голые ключи «Высота»/«Площадь» сохраняются для test_i18n_peaks_strings.
        "Высота": "Height",
        "Высота, отсч.": "Height, cnt",
        "Площадь": "Area",
        "Площадь, отсч.": "Area, cnt",
        "Окно поиска": "Search window",
        "весь файл": "whole file",
        "срезов": "slices",
        "с": "s",
        "мин": "min",
        "ч": "h",
        # Задача #156: нормализация по эффективности регистрации ε(E)
        "Нормализация по эффективности": "Efficiency normalization",
        "Умножить отсчёты каналов на ε_ref/ε(E) — компенсация падения "
        "эффективности фотопика с энергией":
            "Multiply channel counts by ε_ref/ε(E) — compensate the drop of "
            "photopeak efficiency with energy",
        "Загрузить кривую эффективности…": "Load efficiency curve…",
        "Кривые эффективности (*.efr *.efa *.csv *.txt *.json);;Все файлы (*)":
            "Efficiency curves (*.efr *.efa *.csv *.txt *.json);;All files (*)",
        "Кривая эффективности": "Efficiency curve",
        "Не удалось загрузить кривую эффективности:":
            "Failed to load the efficiency curve:",
        "Кривая:": "Curve:",
        # Задача #131: панель «Сегментация по времени» и её строки
        "Сегментация по времени": "Time segmentation",
        "Сегментация по времени…": "Time segmentation…",
        "Разбить запись по времени и идентифицировать нуклиды в каждом сегменте":
            "Split the record over time and identify nuclides in each segment",
        "Сегментировать": "Segment",
        "Сегментов": "Segments",
        "Сегмент": "Segment",
        "кэВ": "keV",
        # Задача #183: единицы приблизительной шкалы counts на секущих плоскостях (view3d.plane_value)
        "отсч/с (≈)": "cnt/s (≈)",
        "отсч. (≈)": "cnt (≈)",
        "нуклиды не идентифицированы": "no nuclides identified",
        "Сегмент / Нуклид": "Segment / Nuclide",
        "Время / линия": "Time / line",
        "Увер. / счёт": "Confid. / count",
        "Категория / Δ": "Category / Δ",
        # Меню «Сервис → Язык»
        "Язык": "Language",
        "Сбросить layout окон": "Reset window layout",
        "Русский": "Russian",
        "English": "English",
        # Тулбар «Вид»
        "Вид": "View",
        " Z-шкала: ": " Z-scale: ",
        # Заголовок окна и статусные сообщения
        "Waterfall Viewer": "Waterfall Viewer",
        "Ошибка загрузки": "Load error",
        # Подписи вкладок
        "3D Waterfall": "3D Waterfall",
        "2D Карта (Время×Энергия)": "2D Map (Time×Energy)",
        "Аналитика": "Analytics",
        # Сообщения статусбара и диалоги открытия
        "Готов. Файл → Открыть… (Ctrl+O)": "Ready. File → Open… (Ctrl+O)",
        "Открыть спектрограмму": "Open spectrogram",
        ("Спектрограммы (*.n42 *.xml *.rcspg *.aswf *.txt);;N42 / XML (*.n42 *.xml);;"
         "RadiaCode (*.rcspg);;AtomSpectra (*.aswf);;AtomSpectra мобильная (*.txt);;"
         "Все файлы (*)"):
            ("Spectrograms (*.n42 *.xml *.rcspg *.aswf *.txt);;N42 / XML (*.n42 *.xml);;"
             "RadiaCode (*.rcspg);;AtomSpectra (*.aswf);;AtomSpectra mobile (*.txt);;"
             "All files (*)"),
        # Задача #169: тулбар «Вид» — палитра/единицы/тумблеры/стили/сброс
        "  Палитра: ": "  Palette: ",
        "Выбрать цветовую палитру": "Choose a color palette",
        "  Единицы: ": "  Units: ",
        "отсчёты": "counts",
        "отсч/с (cps)": "cps",
        "  Время: ": "  Time: ",
        "Оси": "Axes",
        "Подсветка": "Highlight",
        "Подложка": "Floor",
        "Палитра": "Palette",
        "Однотонный": "Solid",
        "Каркас": "Wireframe",
        "Стиль простыни образца": "Sample sheet style",
        "Стиль простыни фона": "Background sheet style",
        "Сброс": "Reset",
        "Показать/скрыть подложку (плоское дно рельефа)":
            "Show/hide the floor (flat base of the relief)",
        "Показать/скрыть простыню образца (основной 3D-рельеф)":
            "Show/hide the sample sheet (the main 3D relief)",
        "Показать/скрыть простыню фона на 3D-спектрограмме":
            "Show/hide the background sheet on the 3D spectrogram",
        "Показать/скрыть кривую фона в окне среза":
            "Show/hide the background curve in the slice plot",
        "Вернуть настройки отображения к значениям по умолчанию":
            "Reset display settings to their defaults",
        # Задача #169: подписи Z-шкалы (awf/ui/zscale.py Z_MODES)
        "Линейная": "Linear",
        "Корень √": "Square root √",
        "Логарифм log10": "Logarithm log10",
        # Задача #169: статусы главного окна, док «Нуклиды», регулировки (knobs)
        "Сначала откройте файл, затем выбирайте фон.":
            "Open a file first, then select the background.",
        "Фон выбран. Доступны «Наложение» и «Вычет».":
            'Background selected. "Overlay" and "Subtract" are available.',
        "Выбор фона": "Background selection",
        "Загрузка": "Loading",
        "Предпросмотр": "Preview",
        "Выберите сетку каналов и калибровку": "Select channel grid and calibration",
        "Файл фона повреждён или прочитан не полностью. Прежний фон сохранён.": "The background file is damaged or incomplete. The previous background has been kept.",
        "Строк на выбранной сетке": "Rows on the selected grid",
        "Файл прочитан частично": "File only partially read",
        "Весь файл · выборка {n} из {total} строк": "Whole file · {n} of {total} rows sampled",
        "Начало файла · выборка {n} из первых {total} строк": "Partial file · {n} of the first {total} rows sampled",
        "Каналы →   Строки ↓   Цвет — логарифм числа отсчётов": "Channels →   Rows ↓   Colour shows log counts",
        "Выборка может пропустить события. Идёт полная проверка файла.": "Sampling may miss events. Full file verification in progress.",
        "Отменить загрузку": "Cancel loading",
        "каналов": "channels",
        "всего отсчётов": "total counts",
        "Нуклиды": "Nuclides",
        "Усиление": "Gain",
        "Гамма": "Gamma",
        "Отсечка": "Clip",
        "Сглаживание E": "Smoothing E",
        "Сглаж. по t": "t-smooth",
        "по сегм.": "by segs",
        "Сглаживать по оси времени внутри каждого временного сегмента независимо": "Smooth time axis within each segment independently",
        "Освещение": "Lighting",
        "Окно t": "t window",
        "вкл": "on",
        "выкл": "off",
        "Включить/выключить эту регулировку": "Enable/disable this adjustment",
        "Сбросить к значению по умолчанию": "Reset to the default value",
        "Сброс всех": "Reset all",
        # Задача #169: док «Сечения (3D)» и панель срезов
        "Секущие плоскости (2 на ось)": "Cutting planes (2 per axis)",
        "Время (с)": "Time (s)",
        "Энергия (кэВ)": "Energy (keV)",
        "Отсчёты (выс.)": "Counts (height)",
        "Файл не загружен": "No file loaded",
        "Энергоокно:": "Energy window:",
        "— откл —": "— off —",
        "— вручную —": "— manual —",
        "лог Y": "log Y",
        "Сброс зума": "Reset zoom",
        "Вернуть полный вид графиков среза и времени":
            "Restore the full view of the slice and time plots",
        "Отсчёты": "Counts",
        "Отсчёты/с": "Counts/s",
        "Время": "Time",                       # #UI-243: подпись оси с датой записи
        "Дата/время": "Date/time",             # #UI-243: переключатель абсолютного времени
        "Фактические дата и время вместо времени от начала записи":
            "Actual date and time instead of time since recording start",
        "Время, с": "Time, s",
        "Время, мин": "Time, min",
        "Время, ч": "Time, h",
        "Отсчёты в полосе": "Counts in band",
        "Скорость в полосе, отсч/с": "Band rate, cps",
        "полоса ROI": "ROI band",
        "энергоокно": "energy window",
        "суммарный cps": "total cps",
        "доза": "dose",
        "Мощность дозы, ": "Dose rate, ",
        "мощность дозы, ": "dose rate, ",
        "мЗв/ч": "mSv/h",
        "мкЗв/ч": "µSv/h",
        # Отчёт целостности (Задача #UI-236)
        "Отчёт целостности…": "Integrity report…",
        "Отчёт о целостности": "Integrity report",
        "=== Отчёт о целостности данных ===": "=== Data integrity report ===",
        "Всего отсчётов": "Total counts",
        "Длительность записи": "Recording duration",
        "Контроль целостности: недоступен (формат без CRC32)":
            "Integrity control: unavailable (format has no CRC32)",
        "CRC32: OK": "CRC32: OK",
        "проверено строк": "rows checked",
        "CRC32: ПОВРЕЖДЕНО СТРОК": "CRC32: CORRUPT ROWS",
        "Номера строк": "Row numbers",
        "CRC32: пропущен (сжатый файл)": "CRC32: skipped (compressed file)",
        "Версия формата ASWF": "ASWF format version",
        # Пропуски во времени (Задача #DATA-6)
        "Пропуски во времени (возможна потеря сегментов)":
            "Time gaps (possible lost segments)",
        "всего": "total",
        "после среза": "after slice",
        "пропуск": "gap",
        "строк": "rows",
        "Сформирован": "Generated",
        "Сохранить отчёт…": "Save report…",
        # Оверлей температуры на 2D-карте (Задача #UI-239)
        "Темп. (2D)": "Temp. (2D)",
        "Наложить кривую температуры детектора на 2D-карту":
            "Overlay the detector temperature curve on the 2D map",
        # Вкладка «Прибор» (Задача #DATA-3)
        "Прибор": "Device",
        "Нет данных прибора.": "No device data.",
        "Экспорт CSV…": "Export CSV…",
        "Мощность дозы, мкЗв/ч": "Dose rate, µSv/h",
        "Температура, °C": "Temperature, °C",
        "Долгота": "Longitude",
        "Широта": "Latitude",
        "Доза": "Dose",
        "Температура": "Temperature",
        "Сохранено": "Saved",
        "Срез времени": "Time slice",
        "Канал (энергия)": "Channel (energy)",
        "Время (срез)": "Time (slice)",
        "Загружено: срезов": "Loaded: slices",
        "Интегральный спектр и полная полоса.": "Integral spectrum, full band.",
        "Выборка: срезы": "Sample: slices",
        "каналы": "channels",
        "Сумма отсчётов": "Total counts",
        "Итого": "Total",
        "отсч/с": "cps",
        # Задача #169: панель «Нуклиды»
        "Библиотека нуклидов": "Nuclide library",
        "Мин. интенс., %:": "Min. intensity, %:",
        "только основные": "major lines only",
        "Категории:": "Categories:",
        "Время жизни:": "Lifetime:",
        "Природные": "Natural",
        "Техногенные": "Technogenic",
        "Медицинские": "Medical",
        "Осколочные (деления)": "Fission products",
        "Без категории": "Uncategorized",
        "Короткоживущие": "Short-lived",
        "Долгоживущие": "Long-lived",
        "T½ неизвестно": "T½ unknown",
        "Добавить из IAEA…": "Add from IAEA…",
        "Снять все": "Uncheck all",
        "выбрано нуклидов": "nuclides selected",
        "линий": "lines",
        "Идентификация по найденным пикам": "Identification from found peaks",
        "мин. увер.:": "min. conf.:",
        "Порог уверенности: кандидаты ниже порога не показываются (меньше ложных)":
            "Confidence threshold: candidates below it are hidden (fewer false hits)",
        "Нуклид": "Nuclide",
        "Уверен.": "Confid.",
        "Категория": "Category",
        "Линий": "Lines",
        "Идентификация": "Identification",
        "нуклид(ов) по": "nuclide(s) from",
        "пик(ам)": "peak(s)",
        "Добавить нуклид из IAEA": "Add nuclide from IAEA",
        "Имя нуклида (например, Th-234, Cs-137):":
            "Nuclide name (e.g. Th-234, Cs-137):",
        "IAEA: загрузка": "IAEA: loading",
        "IAEA: добавлен": "IAEA: added",
        "IAEA: ошибка —": "IAEA: error —",
        "Не удалось загрузить нуклид:": "Failed to load nuclide:",
        "гамма-линий не найдено": "no gamma lines found",
        # Задача #169: вкладка «Аналитика»
        "Проекция:": "Projection:",
        "Кластеры:": "Clusters:",
        "Нормировка": "Normalize",
        "Пересчитать": "Recompute",
        "Загрузите файл и нажмите «Пересчитать».": 'Load a file and press "Recompute".',
        "нажмите «Пересчитать» вручную.": 'press "Recompute" manually.',
        "Срезов": "Slices",
        "Метод недоступен (пакет не установлен):":
            "Method unavailable (package not installed):",
        "Ошибка": "Error",
        "Расчёт…": "Calculating…",
        "Метод": "Method",
        "точек": "points",
        "кластеров": "clusters",
        "дисперсия PCA": "PCA variance",
        "шум": "noise",
        "Кластер": "Cluster",
        "Компонента 1": "Component 1",
        "Компонента 2": "Component 2",
        # Задача #169: диалог «Выбор фона»
        "Из текущего измерения (диапазон срезов)":
            "From the current measurement (slice range)",
        "срезы:": "slices:",
        "Из сечений": "From section planes",
        "Диапазон между секущими плоскостями Времени (3D)":
            "The range between the Time cutting planes (3D)",
        "Из файла (.aswf / .rcspg / .n42 / .txt)": "From a file (.aswf / .rcspg / .n42 / .txt)",
        "файл не выбран": "no file selected",
        "Обзор…": "Browse…",
        "Файл фона": "Background file",
        "Файл фона не выбран.": "No background file selected.",
        "Пустой диапазон срезов.": "Empty slice range.",
        "диапазон времени ≈": "time range ≈",
        "Спектрограммы (*.n42 *.xml *.rcspg *.aswf *.txt);;Все файлы (*)":
            "Spectrograms (*.n42 *.xml *.rcspg *.aswf *.txt);;All files (*)",
        # Задача #169: окно «Цветовая палитра» — заголовок и описания палитр
        "Цветовая палитра": "Color palette",
        "фирменная: синяя база → чёрный → оранжевый":
            "signature: blue base → black → orange",
        "тёмная, контрастная": "dark, high-contrast",
        "мягкая, фиолетово-розовая": "soft, purple-pink",
        "фиолет → жёлтый, без чёрного": "violet → yellow, no black",
        "перцептивная, друг-к-другу слепых": "perceptual, colorblind-friendly",
        "для дальтоников, синь→жёлт": "for colorblind users, blue→yellow",
        "яркая, плавный синий→красн": "vivid, smooth blue→red",
        "классика matlab": "matlab classic",
        "чёрный→красн→жёлт→белый": "black→red→yellow→white",
        "чёрный→синий→белый, спокойная": "black→blue→white, calm",
        "matlab по умолчанию, синь→жёлт": "matlab default, blue→yellow",
        "яркость растёт, ч/б-совместима": "increasing lightness, grayscale-safe",
        "диверг., синий→жёлт→красн": "diverging, blue→yellow→red",
        "голубой→пурпурный, яркая": "cyan→magenta, vivid",
        "моно, для печати": "monochrome, print-friendly",
        # Задача #169: тултипы панелей «Найденные пики» и «Сегментация по времени»
        "Порог значимости Currie L_C (σ): выше → меньше пиков, чище результат":
            "Currie L_C significance threshold (σ): higher → fewer peaks, "
            "cleaner result",
        "Пики ищутся в суммарном по времени (интегральном) спектре всего файла; "
        "дополнительно отмечаются транзиентные пики, значимые в отдельных срезах "
        "(Задача #113). «Высота» и «Площадь» — в отсчётах (сумма по всему файлу).":
            "Peaks are searched in the time-integrated spectrum of the whole file; "
            "transient peaks significant in individual slices are marked as well "
            '(Task #113). "Height" and "Area" are in counts (whole-file sum).',
        "Чувствительность (штраф BIC)": "Sensitivity (BIC penalty)",
        "Штраф BIC за новый сегмент: больше → меньше (крупнее) сегментов":
            "BIC penalty per segment: higher → fewer (coarser) segments",
        # --- #I18N-1: вкладка «Прибор» и диалог калибровки (2026-08-20) ---
        "Калибровка": "Calibration",
        "Калибровка по пикам": "Peak-based calibration",
        "Текущая калибровка": "Current calibration",
        "Пресет:": "Preset:",
        "— выберите —": "— select —",
        "Добавить строки": "Add rows",
        "Добавить строки с истинными энергиями пресета (канал заполните сами)": "Add rows with the preset true energies (fill in the channel yourself)",
        "Из найденных пиков…": "From found peaks…",
        "Взять каналы и энергии из окна «Найденные пики»; истинную энергию впишите": "Take channels and energies from the \"Found peaks\" window; type in the true energy",
        "Нуклиды:": "Nuclides:",
        "Подобрать E ▼": "Suggest E ▼",
        "Ближайшие линии активных нуклидов для выбранной строки": "Nearest lines of active nuclides for the selected row",
        "E тек., кэВ": "E current, keV",
        "E истинная, кэВ": "E true, keV",
        "+ строка": "+ row",
        "− удалить": "− remove",
        "Очистить": "Clear",
        "Степень:": "Degree:",
        "Фит": "Fit",
        "Применить": "Apply",
        "RMSE": "RMSE",
        "Ошибка фита": "Fit error",
        "Нужно >=2 корректных пар.": "At least 2 valid pairs are required.",
        "Порт:": "Port:",
        "Обновить": "Refresh",
        "Подключиться": "Connect",
        "Отключиться": "Disconnect",
        "Подключён": "Connected",
        "Не подключён": "Not connected",
        "Подключение": "Connection",
        "Ошибка подключения": "Connection error",
        "Нет порта": "No port",
        "Выберите COM-порт.": "Select a COM port.",
        "Статус прибора": "Device status",
        "Состояние:": "State:",
        "Время прибора:": "Device time:",
        "Свипов / дропов:": "Sweeps / drops:",
        "Запись .aswf": ".aswf recording",
        "Запись не ведётся": "Not recording",
        "Запись…": "Recording…",
        "Начать запись": "Start recording",
        "Остановить запись": "Stop recording",
        "Запись остановлена": "Recording stopped",
        "Ошибка записи": "Recording error",
        "Папка:": "Folder:",
        "Нет папки": "No folder",
        "Папка для записи .aswf": "Folder for .aswf recording",
        "Выберите папку для записи.": "Select a folder for recording.",
        "(не выбрана)": "(not selected)",
        "GPS": "GPS",
        "CRC32 OK": "CRC32 OK",
        "CRC32 пропущен (сжатый)": "CRC32 skipped (compressed)",
        "CRC32: повреждено строк": "CRC32: corrupted rows",
        # --- #I18N-1: вкладка «Прибор» и диалог калибровки (2026-08-20) ---
        "Калибровка по пикам…": "Peak-based calibration…",
        # --- #I18N-1: вкладка «Прибор» и диалог калибровки (2026-08-20) ---
        "Гамма-1С (NaI 63×63, 15 см)": "Gamma-1S (NaI 63×63, 15 cm)",
    },
}


def current_language() -> str:
    """Код текущего языка ('ru' | 'en')."""
    return _state["lang"]


def tr(ru: str) -> str:
    """Перевод ru-строки на текущий язык. Fallback — сам ru-text."""
    lang = _state["lang"]
    if lang == LANG_RU:
        return ru
    return TRANSLATIONS.get(lang, {}).get(ru, ru)


def set_language(code: str) -> None:
    """Сменить язык. code ∈ SUPPORTED; неизвестный код игнорируется молча
    (UI-вызовы безопасны). Эмитит signals.changed(code) только при реальной смене."""
    if code not in SUPPORTED:
        return
    if _state["lang"] == code:
        return
    _state["lang"] = code
    signals.changed.emit(code)


def reset_for_tests() -> None:
    """Тест-хелпер: сбросить состояние к дефолту (RU). Не для прод-кода."""
    _state["lang"] = DEFAULT