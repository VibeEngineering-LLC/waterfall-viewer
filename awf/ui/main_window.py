from __future__ import annotations
import sys
from threading import Event
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from awf.io.n42_loader import load_n42
from awf.io.rcspg_loader import load_rcspg
from awf.io.aswf_loader import load_aswf
from awf.io.aswf7_io import is_aswf7, load_aswf7
from awf.io.asspg_loader import load_asspg, looks_like_asspg
from awf.io.nuclide_lib import default_library
from awf.ui.view3d import Waterfall3DView, SectionControls
from awf.ui.panels import HeatmapPanel, SlicePanel
from awf.analysis.peaks import auto_calibrate_fwhm_model   # Задача #130: модель FWHM(E) для идентификации
from awf.ui.analytics_panel import AnalyticsPanel
from awf.ui.device_data_panel import DeviceDataPanel   # Задача #DATA-3: вкладка «Прибор»
from awf.ui.integrity_dialog import IntegrityDialog    # Задача #UI-236: отчёт целостности
from awf.ui.background_dialog import BackgroundDialog   # Задача #96
from awf.model.background import (background_from_range, background_from_spectrogram,
                                  subtract_background,   # #138: прямой поканальный вычет сырых данных
                                  tile_background_block)  # #149: трансляция сырого блока на шкалу
from awf.ui.zscale import Z_MODES
from awf.ui.colormaps import COLORMAPS
from awf.ui.palette_dialog import PaletteDialog
from awf.ui.nuclide_panel import NuclidePanel
from awf.ui.peaks_panel import PeaksPanel   # Задача #111: панель «Найденные пики»
from awf.ui.segments_panel import SegmentsPanel   # Задача #131: панель «Сегментация по времени»
from awf.ui.calibration_dialog import CalibrationDialog   # Задача #215: интерактивная калибровка
from awf.model.spectrogram import Calibration   # Задача #215: заменить калибровку после фита
from awf.analysis.segment import segment_by_time, identify_segments   # Задача #131
from awf.analysis.efficiency import (default_gamma1s, load_efficiency_curve,
                                     apply_efficiency)   # Задача #156
from awf.ui.knobs import AdjustPanel, _tbin_mult
from awf.ui.cyclebutton import CycleButton   # Задача #74: переключатель-перебор вместо QComboBox
from awf.ui.style import APP_QSS
from awf.ui import i18n          # Задача #106: переключение языка интерфейса RU↔EN
from awf.ui.help_dialogs import show_help, show_about, check_for_updates   # Задача #182/#202
from awf.ui.overview_zoom import OverviewController   # автосжатие по масштабу для длинных ASWF v7
from awf.ui.i18n import tr       # короткий доступ к переводу: tr("Файл") -> "File" / "Файл"
# Задача #40: организация/приложение для QSettings (запоминание расположения окон между
# запусками). На Windows пишется в реестр HKCU\Software\<ORG>\<APP>.
SETTINGS_ORG = "VibeEngineering-LLC"
SETTINGS_APP = "AtomSpectraWaterfallViewer"

def load_spectrogram(path: str, *, max_slices: int | None = None, progress=None, preview=None, cancelled=None, grid_key=None):
    """Диспетчер загрузчиков по расширению: .aswf -> AtomSpectra, .rcspg -> RadiaCode,
    .txt -> текстовая спектрограмма мобильной AtomSpectra (Задача #DATA-7, распознаётся по
    сигнатуре 'FORMAT:' внутри файла, а не по расширению), иначе -> N42/XML.
    progress(done, total) — процент чтения длинного ASWF v7/v8 (вызывается из потока загрузки)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".aswf":
        if is_aswf7(path):   # ASW7/ASW8: длинный файл читается сжатым по времени обзором
            return load_aswf7(path, max_slices=max_slices, progress=progress,
                              preview=preview, cancelled=cancelled, grid_key=grid_key, separate_grids=True)
        return load_aswf(path, max_slices=max_slices)   # прежний ASWF v3–v6
    if suffix == ".rcspg":
        return load_rcspg(path, max_slices=max_slices)
    if suffix == ".txt" and looks_like_asspg(path):
        return load_asspg(path, max_slices=max_slices)
    return load_n42(path, max_slices=max_slices)

class LoaderThread(QtCore.QThread):
    """Фоновая загрузка спектрограммы, чтобы не блокировать UI. Результат/ошибка — через сигналы."""
    preview = QtCore.Signal(object, object, bool)
    loaded = QtCore.Signal(object)   # несёт Spectrogram
    failed = QtCore.Signal(str)      # текст ошибки
    progress = QtCore.Signal(int, int)   # прочитано строк, всего строк

    def __init__(self, path: str, max_slices: int | None = None, parent=None, grid_key=None):
        super().__init__(parent)
        self._path = path
        self._max_slices = max_slices
        self.grid_key = grid_key
        self.preview_ready = Event()

    def _send_preview(self, image, extent, whole):
        self.preview.emit(image, extent, whole)
        # Пока Qt создаёт первую карту, не занимать GIL декодированием.
        # Ограничение страхует от закрытия окна и отсутствия подписчика.
        if not self.preview_ready.is_set():
            self.preview_ready.wait(0.15)
            self.preview_ready.set()

    def run(self) -> None:
        try:
            sg = load_spectrogram(self._path, max_slices=self._max_slices, progress=self.progress.emit,
                                   preview=self._send_preview, cancelled=self.isInterruptionRequested,
                                   grid_key=self.grid_key)
            self.loaded.emit(sg)
        except Exception as exc:  # любую ошибку отдать в UI-поток, не падать
            self.failed.emit(f"{type(exc).__name__}: {exc}")

class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        # Задача #106: i18n — QSettings и язык СНАЧАЛА, потому что подписи меню/тулбара
        # ниже регистрируются через self._register_i18n(...) уже с tr() применённым.
        self._settings = QtCore.QSettings(SETTINGS_ORG, SETTINGS_APP)
        saved_lang = self._settings.value("interface/language", i18n.DEFAULT, type=str)
        i18n.set_language(saved_lang)
        self._i18n_widgets: list[tuple[object, str]] = []
        i18n.signals.changed.connect(self._on_language_changed)
        self._register_i18n(self.setWindowTitle, "Waterfall Viewer")
        self.resize(1280, 800)
        # Задача #117: тему ставим и на уровне ПРИЛОЖЕНИЯ, не только окна. Контекстные
        # меню pyqtgraph (ViewBoxMenu) — popup БЕЗ QWidget-родителя, поэтому stylesheet
        # окна до них не каскадирует и они рисуются системной светлой темой. app-level
        # QSS достаёт и такие parentless-попапы (меню/субменю/спинбоксы экспорта).
        _app = QtWidgets.QApplication.instance()
        if _app is not None:
            _app.setStyleSheet(APP_QSS)
        self.setStyleSheet(APP_QSS)    # серая градиентная схема оформления (Замечание IV-R1)
        self._sg = None
        self._sg_full = None
        self._preview = None
        self._loader = None            # ссылка на текущий поток (чтобы не был собран GC)
        # Задача #96: фон и вычитание. _bg_cps — поканальная скорость фона (cps), выровненная по
        # энергии текущего файла; _bg_subtract/_bg_overlay — состояние пунктов меню «Анализ».
        self._bg_cps = None
        self._bg_raw = None        # Задача #139: (counts_блок, lt_блок) сырого фонового окна (range-источник)
        self._bg_subtract = False
        self._bg_overlay = False
        # Задача #156: нормализация по эффективности ε(E). Кривая — свойство детектора,
        # переживает загрузку нового файла; по умолчанию — измеренная Гамма-1С.
        self._eff_curve = default_gamma1s()
        self._eff_normalize = False

        # центральная область: вкладки 3D / 2D
        self._tabs = QtWidgets.QTabWidget()
        self._view3d = Waterfall3DView()
        self._heatmap = HeatmapPanel()
        self._analytics = AnalyticsPanel()      # вкладка «Аналитика» (Задача 26)
        # Задача #106: подписи вкладок через i18n-реестр (см. _register_i18n / _retranslate_ui)
        _idx_3d = self._tabs.addTab(self._view3d, "3D Waterfall")
        _idx_2d = self._tabs.addTab(self._heatmap, "2D Карта (Время×Энергия)")
        _idx_an = self._tabs.addTab(self._analytics, "Аналитика")
        self._device_data = DeviceDataPanel()   # Задача #DATA-3: доза/температура/GPS + CSV
        _idx_dd = self._tabs.addTab(self._device_data, "Прибор")
        self._register_i18n(lambda s: self._tabs.setTabText(_idx_3d, s), "3D Waterfall")
        self._register_i18n(lambda s: self._tabs.setTabText(_idx_2d, s), "2D Карта (Время×Энергия)")
        self._register_i18n(lambda s: self._tabs.setTabText(_idx_an, s), "Аналитика")
        self._register_i18n(lambda s: self._tabs.setTabText(_idx_dd, s), "Прибор")
        self.setCentralWidget(self._tabs)

        # правый док: срезы/сечения/выборки
        self._slices = SlicePanel()
        dock = QtWidgets.QDockWidget(tr("Срезы / Сечения / Выборки"), self)
        dock.setObjectName("dock_slices")   # Задача #40: имя нужно saveState/restoreState
        self._register_i18n(dock.setWindowTitle, "Срезы / Сечения / Выборки")   # Задача #169
        dock.setWidget(self._slices)
        dock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)
        self._slices_dock = dock

        # связь выборки на карте -> панель срезов
        self._heatmap.roiChanged.connect(self._slices.show_roi)
        # клик по точке проекции в «Аналитике» -> показать соответствующий срез (Задача 26)
        self._analytics.sliceClicked.connect(self._on_analytics_slice)

        # правый док: секущие плоскости 3D (Задача 13) — во вкладке поверх дока срезов
        self._sections = SectionControls()
        self._sdock = QtWidgets.QDockWidget(tr("Сечения (3D)"), self)
        self._sdock.setObjectName("dock_sections")   # Задача #40
        self._register_i18n(self._sdock.setWindowTitle, "Сечения (3D)")   # Задача #169
        self._sdock.setWidget(self._sections)
        self._sdock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.addDockWidget(QtCore.Qt.RightDockWidgetArea, self._sdock)
        self._sections.planeChanged.connect(self._on_plane_changed)

        # левый док: библиотека нуклидов; выбор -> вертикальные маркеры энергий на спектре
        self._nuclides = NuclidePanel(default_library())
        ndock = QtWidgets.QDockWidget(tr("Библиотека нуклидов"), self)
        ndock.setObjectName("dock_nuclide_lib")   # Задача #173
        self._register_i18n(ndock.setWindowTitle, "Библиотека нуклидов")
        ndock.setWidget(self._nuclides)
        ndock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, ndock)
        self._nlib_dock = ndock
        nidock = QtWidgets.QDockWidget(tr("Идентификация по найденным пикам"), self)
        nidock.setObjectName("dock_nuclide_ident")   # Задача #173
        self._register_i18n(nidock.setWindowTitle, "Идентификация по найденным пикам")
        nidock.setWidget(self._nuclides.ident_widget)
        nidock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, nidock)
        self.tabifyDockWidget(ndock, nidock)
        self._nident_dock = nidock

        # Задача #35: правило QSS «QDockWidget > QWidget» красит тело панелей только при
        # WA_StyledBackground — кастомные QWidget-подклассы иначе игнорируют background из
        # таблицы стилей, и откреплённый (floating) док показывает системный светлый фон.
        # Сцены pyqtgraph внутри SlicePanel не затронуты — они потомки панели, не дока.
        for _panel in (self._slices, self._sections, self._nuclides,
                       self._nuclides.ident_widget):
            _panel.setAttribute(QtCore.Qt.WA_StyledBackground, True)

        self._nuclides.linesChanged.connect(self._slices.set_nuclide_lines)
        # те же энергии нуклидов -> вертикальные лучи-маркеры в 3D (Задача 15)
        self._nuclides.linesChanged.connect(self._view3d.set_energy_lines)
        # и -> подсветка столбцов на 2D-карте (Задача 18)
        self._nuclides.linesChanged.connect(self._heatmap.set_energy_lines)

        # Задача #55: панель регулировок отображения (рукоятки) в отдельном доке.
        # 6 ручек (усиление/гамма/отсечка/сглаживание/освещение + «Окно t» — ширина выборки по
        # времени, #56) с индивидуальными вкл/выкл и сбросом + общий выключатель (bypass к
        # дефолтам). Старые имена _*_slider оставлены алиасами на сами ручки (Knob имеет
        # QSlider-совместимый API) — внешний код/тесты целы.
        self._adjust = AdjustPanel()
        adock = QtWidgets.QDockWidget(tr("Регулировки отображения"), self)
        adock.setObjectName("dock_adjust")          # Задача #40: имя нужно saveState/restoreState
        self._register_i18n(adock.setWindowTitle, "Регулировки отображения")   # Задача #169
        adock.setWidget(self._adjust)
        adock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, adock)
        self._adock = adock   # Задача #115: ссылка для пункта меню «Инструменты»
        self._wire_adjust_panel()

        # Задача #111: панель «Найденные пики» в левом доке.
        self._peaks_panel = PeaksPanel()
        self._peaks_panel.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        pdock = QtWidgets.QDockWidget("Найденные пики", self)
        pdock.setObjectName("dock_peaks")    # Задача #40: имя нужно saveState/restoreState
        pdock.setWidget(self._peaks_panel)
        pdock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, pdock)
        self.tabifyDockWidget(adock, pdock)
        self._peaks_dock = pdock
        self._register_i18n(pdock.setWindowTitle, "Найденные пики")
        # Связь: sigma → view3d, view3d._found_peaks() → panel.set_peaks()
        self._peaks_panel.sigmaChanged.connect(self._on_peaks_sigma_changed)
        # Задача #124: клик по строке пика → подсветка гребня на 3D;
        # чекбокс «Показать» → видимость гребня этого пика на 3D-спектрограмме.
        self._peaks_panel.peakSelected.connect(self._view3d.set_peak_highlight)
        self._peaks_panel.peakVisibilityChanged.connect(self._view3d.set_peak_visible)

        # Задача #131: панель «Сегментация по времени» — авто-сегменты записи + посегментная
        # идентификация нуклидов. Док рядом с «Найденными пиками» (та же левая стопка вкладок).
        self._segments_panel = SegmentsPanel()
        self._segments_panel.setAttribute(QtCore.Qt.WA_StyledBackground, True)
        segdock = QtWidgets.QDockWidget("Сегментация по времени", self)
        segdock.setObjectName("dock_segments")    # Задача #40: имя нужно saveState/restoreState
        segdock.setWidget(self._segments_panel)
        segdock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea)
        self.addDockWidget(QtCore.Qt.LeftDockWidgetArea, segdock)
        self.tabifyDockWidget(pdock, segdock)
        self._segments_dock = segdock
        self._register_i18n(segdock.setWindowTitle, "Сегментация по времени")
        # клик по нуклиду в дереве сегментов → отметить его в библиотеке (подсветка линий)
        self._segments_panel.recomputeRequested.connect(self._on_segment_recompute)
        self._segments_panel.nuclideSelected.connect(self._nuclides._check_nuclide)

        self._build_menu()
        self._build_toolbar()
        # Задача #62: строка статуса была скучена — задаём минимальную высоту и шрифт в коде
        # (QSS min-height сам бар QStatusBar в Qt не применяет, высота берётся из layout).
        sb = self.statusBar()
        sb.setMinimumHeight(28)
        f = sb.font(); f.setPointSize(max(10, f.pointSize() + 1)); sb.setFont(f)
        self._cancel_button = QtWidgets.QPushButton(tr("Отменить загрузку"), self)
        self._cancel_button.hide()
        self._cancel_button.clicked.connect(self._cancel_load)
        self.statusBar().addPermanentWidget(self._cancel_button)
        self._overview_ctl = OverviewController(self)   # обзор длинного v7 и дочитка приближённого участка
        sb.showMessage(tr("Готов. Файл → Открыть… (Ctrl+O)"))

        # Задача #40: восстановить геометрию окна и раскладку доков/тулбара из прошлого запуска.
        # Вызывается ПОСЛЕ создания всех доков/тулбара (иначе restoreState не к чему применять).
        # Задача #106: self._settings уже создан в начале __init__ (нужен для загрузки языка),
        # повторная инициализация снята.
        self._restore_layout()

    def _wire_adjust_panel(self) -> None:
        """Задача #55: алиасы старых имён слайдеров на сами ручки (Knob ≈ QSlider по API),
        кэш применённых значений и подписка на изменения панели регулировок."""
        self._gain_slider = self._adjust.rows["gain"].knob
        self._gamma_slider = self._adjust.rows["gamma"].knob
        self._clip_slider = self._adjust.rows["clip"].knob
        self._smooth_slider = self._adjust.rows["smooth"].knob
        self._light_slider = self._adjust.rows["light"].knob
        self._adj_last = self._adjust.values()
        self._adjust.changed.connect(self._on_adjust_changed)

    def _restore_layout(self) -> None:
        """Применить сохранённые QSettings геометрию/состояние окна, если они есть."""
        geo = self._settings.value("geometry")
        state = self._settings.value("windowState")
        if geo is not None:
            self.restoreGeometry(geo)
        if state is not None:
            self.restoreState(state)
        else:
            self._apply_default_layout()

    def _apply_default_layout(self) -> None:
        """Дефолтный layout первого запуска: левые доки скрыты, правые (Срезы + Сечения) видны."""
        for d in (self._nlib_dock, self._nident_dock, self._adock,
                  self._peaks_dock, self._segments_dock):
            d.hide()

    def _reset_layout(self) -> None:
        """Сброс layout к заводскому (Сервис → Сбросить layout окон)."""
        self._settings.remove("geometry")
        self._settings.remove("windowState")
        self._apply_default_layout()

    def closeEvent(self, event) -> None:
        """Задача #40: сохранить геометрию и раскладку доков/тулбара при закрытии окна."""
        self._cancel_load()
        self._overview_ctl.shutdown()
        for worker in self.findChildren(LoaderThread):
            worker.wait()
        self._settings.setValue("geometry", self.saveGeometry())
        self._settings.setValue("windowState", self.saveState())
        super().closeEvent(event)

    def _register_i18n(self, setter, ru_key: str) -> None:
        """Задача #106: запомнить виджет в i18n-реестре и сразу применить tr()."""
        self._i18n_widgets.append((setter, ru_key))
        setter(tr(ru_key))

    def _on_language_changed(self, code: str) -> None:
        """Задача #106: реакция на смену языка — сохранить выбор и перерисовать всё зарегистрированное."""
        self._settings.setValue("interface/language", code)
        for setter, key in self._i18n_widgets:
            try:
                setter(tr(key))
            except RuntimeError:
                pass
        # Задача #111: PeaksPanel имеет собственный retranslate() для заголовков колонок
        try:
            self._peaks_panel.retranslate()
        except (AttributeError, RuntimeError):
            pass
        # Задача #131: SegmentsPanel — собственный retranslate() заголовков/кнопки/статуса
        try:
            self._segments_panel.retranslate()
        except (AttributeError, RuntimeError):
            pass
        # Задача #169: остальные панели/контролы с собственным retranslate()
        for name in ("_nuclides", "_analytics", "_heatmap", "_slices",
                     "_sections", "_adjust", "_device_data"):
            panel = getattr(self, name, None)
            try:
                panel.retranslate()
            except (AttributeError, RuntimeError):
                pass
        # #I18N-1: подписи, которые собираются из ДАННЫХ, а не из статичных ключей.
        # retranslate() панелей их не трогает, поэтому на EN оставались русскими:
        # значения секущих плоскостей («0.0 кэВ», «0.0 с», «0.0 отсч/с (≈)») и имя
        # кривой ε(E) в статусбаре. Пересобираем штатными механизмами.
        try:
            self._sections.emit_all()      # переиспустить planeChanged -> подписи через tr(unit)
        except (AttributeError, RuntimeError):
            pass
        try:
            self._update_eff_info()        # «Кривая: …» в статусбаре
        except (AttributeError, RuntimeError):
            pass

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("Файл")
        self._register_i18n(menu.setTitle, "Файл")   # Задача #106
        act_open = QtGui.QAction("Открыть…", self)
        act_open.setShortcut(QtGui.QKeySequence.Open)
        act_open.triggered.connect(self._open_dialog)
        self._register_i18n(act_open.setText, "Открыть…")
        menu.addAction(act_open)
        # Задача #216: сохранение в .aswf с текущей калибровкой
        act_save_as = QtGui.QAction("Сохранить как…", self)
        act_save_as.setShortcut(QtGui.QKeySequence("Ctrl+Shift+S"))
        act_save_as.triggered.connect(self._save_as_aswf)
        self._register_i18n(act_save_as.setText, "Сохранить как…")
        menu.addAction(act_save_as)
        # Задача #217: экспорт агрегированного спектра в BecqMoni/LSRM/InterSpec
        act_export = QtGui.QAction("Экспорт спектра…", self)
        act_export.setShortcut(QtGui.QKeySequence("Ctrl+E"))  # #MENU-4
        act_export.triggered.connect(self._export_spectrum)
        self._register_i18n(act_export.setText, "Экспорт спектра…")
        menu.addAction(act_export)
        self._act_export_sel = QtGui.QAction("Экспортировать выделенный участок", self)   # Задача #UI-253
        self._act_export_sel.setCheckable(True)
        self._act_export_sel.setChecked(True)
        self._register_i18n(self._act_export_sel.setText, "Экспортировать выделенный участок")
        menu.addAction(self._act_export_sel)
        # Задача #UI-236: повторный показ отчёта целостности текущего файла
        act_integrity = QtGui.QAction("Отчёт целостности…", self)
        act_integrity.triggered.connect(self._show_integrity_report)
        self._register_i18n(act_integrity.setText, "Отчёт целостности…")
        menu.addAction(act_integrity)
        menu.addSeparator()
        act_quit = QtGui.QAction("Выход", self)
        act_quit.setShortcut(QtGui.QKeySequence.Quit)
        act_quit.triggered.connect(self.close)
        self._register_i18n(act_quit.setText, "Выход")
        menu.addAction(act_quit)
        self._build_stub_menus()   # Задача #75: каркас верхних меню (наполнение позже)

    def _build_stub_menus(self) -> None:
        """#MENU-2 (после #75): порядок Файл→Вид→Анализ→Калибровка→Сервис→Справка.
        «Изотопы» и «О программе» верхнего уровня убраны — доки нуклидов в «Вид»,
        About/Updates в «Справке» (Windows-конвенция)."""
        bar = self.menuBar()
        self._menus = {}
        spec = [
            ("view", "Вид"),                 # #MENU-2: было «Инструменты»
            ("analysis", "Анализ"),
            ("calibration", "Калибровка"),   # #215: перекалибровка
            ("service", "Сервис"),
            ("help", "Справка"),             # #MENU-2: было «Помощь» + смёржено «О программе»
        ]
        for key, title in spec:
            m = bar.addMenu(title)
            self._register_i18n(m.setTitle, title)   # Задача #106: подпись меню через tr()
            if key == "view":
                self._build_view_menu(m)         # #MENU-2: доки (было _build_tools_menu)
            elif key == "analysis":
                self._build_analysis_menu(m)     # #96: фон и вычитание
            elif key == "calibration":
                self._build_calibration_menu(m)  # #215
            elif key == "service":
                self._build_service_menu(m)      # #106: язык RU/EN
            elif key == "help":
                self._build_help_menu(m)         # #MENU-2: Справка + About + Updates
            self._menus[key] = m

    def _build_calibration_menu(self, m) -> None:
        """Задача #215: пункты меню «Калибровка»."""
        act_fit = QtGui.QAction("Калибровка по пикам…", self)
        act_fit.setShortcut(QtGui.QKeySequence("Ctrl+K"))  # #MENU-4
        act_fit.triggered.connect(self._open_calibration_dialog)
        self._register_i18n(act_fit.setText, "Калибровка по пикам…")
        m.addAction(act_fit)

    def _build_analysis_menu(self, m) -> None:
        """Задача #96: пункты «Анализ» — фон и вычитание. «Выбор фона» задаёт поканальный фон
        (диапазон срезов текущего файла или отдельный файл); «Наложение» рисует фон поверх
        спектра среза; «Вычет» вычитает фон из всего водопада (3D/2D/срез), отрицательное -> 0."""
        # #MENU-3: группа «Фон» — подменю. #MENU-4: хоткеи Ctrl+B / Ctrl+Shift+B.
        bg_menu = m.addMenu("Фон")
        self._bg_menu = bg_menu  # держим Python-ref: PySide6 иначе может GC-нуть wrapper подменю
        self._register_i18n(bg_menu.setTitle, "Фон")
        act_sel = QtGui.QAction("Выбор фона…", self)
        act_sel.setShortcut(QtGui.QKeySequence("Ctrl+B"))
        act_sel.triggered.connect(self._on_bg_select)
        self._register_i18n(act_sel.setText, "Выбор фона…")
        bg_menu.addAction(act_sel)
        self._act_bg_overlay = QtGui.QAction("Наложение фона", self)
        self._act_bg_overlay.setCheckable(True)
        self._act_bg_overlay.setEnabled(False)
        self._act_bg_overlay.toggled.connect(self._on_bg_overlay_toggled)
        self._register_i18n(self._act_bg_overlay.setText, "Наложение фона")
        bg_menu.addAction(self._act_bg_overlay)
        self._act_bg_subtract = QtGui.QAction("Вычет фона", self)
        self._act_bg_subtract.setShortcut(QtGui.QKeySequence("Ctrl+Shift+B"))
        self._act_bg_subtract.setCheckable(True)
        self._act_bg_subtract.setEnabled(False)
        self._act_bg_subtract.toggled.connect(self._on_bg_subtract_toggled)
        self._register_i18n(self._act_bg_subtract.setText, "Вычет фона")
        bg_menu.addAction(self._act_bg_subtract)
        m.addSeparator()
        # Задача #104: оверлей мощности дозы (только RadiaCode .rcspg, калибровка RC-103)
        self._act_dose = QtGui.QAction("Мощность дозы (RadiaCode)", self)
        self._act_dose.setCheckable(True)
        self._act_dose.setChecked(False)
        self._act_dose.setEnabled(False)
        self._register_i18n(self._act_dose.setText, "Мощность дозы (RadiaCode)")
        self._register_i18n(self._act_dose.setToolTip, "Калибровка дозы доступна только для RadiaCode (.rcspg)")
        self._act_dose.toggled.connect(self._on_dose_toggled)
        m.addAction(self._act_dose)
        m.addSeparator()
        # #MENU-3: группа «Пики» — подменю. #MENU-4: Ctrl+F / Ctrl+T.
        peaks_menu = m.addMenu("Пики")
        self._peaks_menu = peaks_menu
        self._register_i18n(peaks_menu.setTitle, "Пики")
        # #110: поиск фотопиков (Mariscotti + Currie) на 3D-спектрограмме.
        self._act_peaks = QtGui.QAction("Поиск пиков", self)
        self._act_peaks.setShortcut(QtGui.QKeySequence("Ctrl+F"))
        self._act_peaks.setCheckable(True)
        self._act_peaks.setChecked(False)
        self._register_i18n(self._act_peaks.setText, "Поиск пиков")
        self._register_i18n(self._act_peaks.setToolTip,
                            "Отметить найденные фотопики на 3D-спектрограмме")
        self._act_peaks.toggled.connect(self._on_peaks_toggled)
        peaks_menu.addAction(self._act_peaks)
        # #131: авто-сегментация по времени + посегментная идентификация.
        self._act_segments = QtGui.QAction("Сегментация по времени…", self)
        self._act_segments.setShortcut(QtGui.QKeySequence("Ctrl+T"))
        self._register_i18n(self._act_segments.setText, "Сегментация по времени…")
        self._register_i18n(self._act_segments.setToolTip,
                            "Разбить запись по времени и идентифицировать нуклиды в каждом сегменте")
        self._act_segments.triggered.connect(self._on_segments_action)
        peaks_menu.addAction(self._act_segments)
        m.addSeparator()
        # #MENU-3: группа «Эффективность» — подменю. #156: ε(E)-нормализация.
        eff_menu = m.addMenu("Эффективность")
        self._eff_menu = eff_menu
        self._register_i18n(eff_menu.setTitle, "Эффективность")
        self._act_eff_norm = QtGui.QAction("Нормализация по эффективности", self)
        self._act_eff_norm.setCheckable(True)
        self._act_eff_norm.setChecked(False)
        self._register_i18n(self._act_eff_norm.setText, "Нормализация по эффективности")
        self._register_i18n(self._act_eff_norm.setToolTip,
                            "Умножить отсчёты каналов на ε_ref/ε(E) — компенсация падения "
                            "эффективности фотопика с энергией")
        self._act_eff_norm.toggled.connect(self._on_eff_norm_toggled)
        eff_menu.addAction(self._act_eff_norm)
        act_eff_load = QtGui.QAction("Загрузить кривую эффективности…", self)
        self._register_i18n(act_eff_load.setText, "Загрузить кривую эффективности…")
        act_eff_load.triggered.connect(self._on_eff_load)
        eff_menu.addAction(act_eff_load)
        # #MENU-5: имя текущей кривой ε(E) переехало из меню в статусбар (QLabel).
        self._update_eff_info()

    def _build_service_menu(self, m) -> None:
        """Задача #106: «Сервис» → подменю «Язык» с пунктами Русский / English (QActionGroup,
        эксклюзивный выбор, отмеченный текущий язык). Смена пункта — i18n.set_language(code)."""
        lang_menu = m.addMenu("Язык")
        self._register_i18n(lang_menu.setTitle, "Язык")
        group = QtGui.QActionGroup(self)
        group.setExclusive(True)
        cur = i18n.current_language()
        for code, ru_label in ((i18n.LANG_RU, "Русский"), (i18n.LANG_EN, "English")):
            act = QtGui.QAction(ru_label, self)
            act.setCheckable(True)
            act.setChecked(code == cur)
            act.triggered.connect(lambda _checked, c=code: i18n.set_language(c))
            self._register_i18n(act.setText, ru_label)
            group.addAction(act)
            lang_menu.addAction(act)
        m.addSeparator()
        act_reset_layout = QtGui.QAction("Сбросить layout окон", self)
        self._register_i18n(act_reset_layout.setText, "Сбросить layout окон")
        act_reset_layout.triggered.connect(self._reset_layout)
        m.addAction(act_reset_layout)

    def _build_view_menu(self, m) -> None:
        """#MENU-2 (было _build_tools_menu, #115): меню «Вид» — все окна-доки.
        toggleViewAction на каждый док. Нуклидные доки #173 добавлены сюда единожды
        (дубли из бывшего меню «Изотопы» устранены)."""
        for dock, label in (
            (self._peaks_dock, "Найденные пики"),
            (self._segments_dock, "Сегментация по времени"),   # Задача #131
            (self._slices_dock, "Срезы / Сечения / Выборки"),
            (self._sdock, "Сечения (3D)"),
            (self._adock, "Регулировки отображения"),
        ):
            act = dock.toggleViewAction()
            self._register_i18n(act.setText, label)
            m.addAction(act)
        m.addSeparator()
        # #173: два дока нуклидов (переехали из бывшего меню «Изотопы»)
        act_nlib = self._nlib_dock.toggleViewAction()
        self._register_i18n(act_nlib.setText, "Библиотека нуклидов")
        m.addAction(act_nlib)
        act_nident = self._nident_dock.toggleViewAction()
        self._register_i18n(act_nident.setText, "Идентификация по найденным пикам")
        m.addAction(act_nident)

    def _build_help_menu(self, m) -> None:
        """#MENU-2: «Справка» — было «Помощь» + смёржено «О программе»
        (Windows-конвенция: About + Updates в Help)."""
        act_help = QtGui.QAction("Справка…", self)
        act_help.setShortcut(QtGui.QKeySequence("F1"))
        act_help.triggered.connect(lambda: show_help(self))
        self._register_i18n(act_help.setText, "Справка…")
        m.addAction(act_help)
        m.addSeparator()
        act_upd = QtGui.QAction("Проверить обновления", self)
        act_upd.triggered.connect(lambda: check_for_updates(self))
        self._register_i18n(act_upd.setText, "Проверить обновления")
        m.addAction(act_upd)
        act_about = QtGui.QAction("О программе…", self)
        act_about.triggered.connect(lambda: show_about(self))
        self._register_i18n(act_about.setText, "О программе…")
        m.addAction(act_about)

    def _build_toolbar(self) -> None:
        tb = self.addToolBar("Вид")
        tb.setObjectName("toolbar_view")   # Задача #40: имя нужно saveState/restoreState
        self._register_i18n(tb.setWindowTitle, "Вид")   # Задача #106
        _lab_z = QtWidgets.QLabel(" Z-шкала: ")
        self._register_i18n(_lab_z.setText, " Z-шкала: ")
        tb.addWidget(_lab_z)
        self._z_combo = CycleButton()   # Задача #74: клик = следующее значение, колесо = листать
        for _zi, (key, label) in enumerate(Z_MODES):   # Задача #169: tr + ретранслейт
            self._z_combo.addItem(tr(label), key)
            self._register_i18n(
                lambda s, i=_zi: self._z_combo.setItemText(i, s), label)
        self._z_combo.setCurrentIndex(2)  # по умолчанию log (как было до переключателя)
        self._z_combo.currentIndexChanged.connect(self._on_z_scale_changed)
        tb.addWidget(self._z_combo)
        _lab_pal = QtWidgets.QLabel(tr("  Палитра: "))   # Задача #169
        self._register_i18n(_lab_pal.setText, "  Палитра: ")
        tb.addWidget(_lab_pal)
        self._cmap_name = "jet"                            # Задача #102/#177: текущий ключ (дефолт — Jet)
        self._cmap_btn = QtWidgets.QToolButton()          # кнопка открывает окно «Цветовая палитра»
        self._cmap_btn.setText("Jet")
        self._register_i18n(self._cmap_btn.setToolTip, "Выбрать цветовую палитру")
        self._cmap_btn.clicked.connect(self._open_palette_dialog)
        tb.addWidget(self._cmap_btn)
        _lab_u = QtWidgets.QLabel(tr("  Единицы: "))  # Задача #44: счёт / скорость счёта
        self._register_i18n(_lab_u.setText, "  Единицы: ")
        tb.addWidget(_lab_u)
        self._unit_combo = CycleButton()   # Задача #74: клик = следующее значение, колесо = листать
        for _ui, (label, key) in enumerate((("отсчёты", "counts"), ("отсч/с (cps)", "cps"))):
            self._unit_combo.addItem(tr(label), key)
            self._register_i18n(
                lambda s, i=_ui: self._unit_combo.setItemText(i, s), label)
        self._unit_combo.setCurrentIndex(1)   # Задача #53: дефолт — cps (connect ниже, сигнал не шлём)
        self._unit_combo.currentIndexChanged.connect(self._on_unit_changed)
        tb.addWidget(self._unit_combo)
        _lab_t = QtWidgets.QLabel(tr("  Время: "))  # Задача #64: единицы оси времени 3D-сетки
        self._register_i18n(_lab_t.setText, "  Время: ")   # Задача #169
        tb.addWidget(_lab_t)
        self._tunit_combo = CycleButton()   # Задача #74: клик = следующее значение, колесо = листать
        for _ti, unit in enumerate(("с", "мин", "ч")):
            self._tunit_combo.addItem(tr(unit), unit)
            self._register_i18n(
                lambda s, i=_ti: self._tunit_combo.setItemText(i, s), unit)
        self._tunit_combo.setCurrentIndex(0)          # дефолт — секунды
        self._tunit_combo.currentIndexChanged.connect(self._on_time_unit_changed)
        tb.addWidget(self._tunit_combo)
        # Задача #UI-243: шкалы времени — фактические дата/время вместо смещения от начала
        self._abstime_check = QtWidgets.QCheckBox(tr("Дата/время"))
        self._abstime_check.setToolTip(tr("Фактические дата и время вместо времени от начала записи"))
        self._abstime_check.toggled.connect(self._on_abs_time_toggled)
        self._register_i18n(self._abstime_check.setText, "Дата/время")
        self._register_i18n(self._abstime_check.setToolTip,
                            "Фактические дата и время вместо времени от начала записи")
        tb.addWidget(self._abstime_check)
        self._axes_check = QtWidgets.QCheckBox(tr("Оси"))  # подписи делений 3D (Задача 14)
        self._axes_check.setChecked(True)
        self._axes_check.toggled.connect(self._on_axes_toggled)
        self._register_i18n(self._axes_check.setText, "Оси")   # Задача #169
        tb.addWidget(self._axes_check)
        self._hl_check = QtWidgets.QCheckBox(tr("Подсветка"))  # подсветка выбранных пиков (Задача 18)
        self._hl_check.setChecked(False)
        self._hl_check.toggled.connect(self._on_highlight_toggled)
        self._register_i18n(self._hl_check.setText, "Подсветка")   # Задача #169
        tb.addWidget(self._hl_check)
        self._floor_check = QtWidgets.QCheckBox(tr("Подложка"))  # Задача #76: дно рельефа (фиолет. прямоугольник)
        self._floor_check.setChecked(False)   # Задача #150: по умолчанию подложка выключена
        self._register_i18n(self._floor_check.setText, "Подложка")   # Задача #169
        self._register_i18n(self._floor_check.setToolTip,
                            "Показать/скрыть подложку (плоское дно рельефа)")
        self._floor_check.toggled.connect(self._on_floor_toggled)
        tb.addWidget(self._floor_check)
        # Задача #UI-239: оверлей температуры детектора на 2D-карте (вертикальная кривая)
        self._temp2d_check = QtWidgets.QCheckBox(tr("Темп. (2D)"))
        self._temp2d_check.setChecked(False)
        self._register_i18n(self._temp2d_check.setText, "Темп. (2D)")
        self._register_i18n(self._temp2d_check.setToolTip,
                            "Наложить кривую температуры детектора на 2D-карту")
        self._temp2d_check.toggled.connect(
            lambda on: self._heatmap.set_temp_overlay(bool(on)))
        tb.addWidget(self._temp2d_check)
        # Задача #143: тумблер «Простыня образца» — основной 3D-рельеф спектрограммы.
        self._surface_check = QtWidgets.QCheckBox("Простыня образца")
        self._surface_check.setChecked(True)
        self._register_i18n(self._surface_check.setToolTip,
                            "Показать/скрыть простыню образца (основной 3D-рельеф)")
        self._surface_check.toggled.connect(self._on_surface_toggled)
        self._register_i18n(self._surface_check.setText, "Простыня образца")
        tb.addWidget(self._surface_check)
        # Задача #142: по-элементная видимость наложения фона (активны в режиме «Наложение фона»)
        self._bg_sheet_check = QtWidgets.QCheckBox("Простыня фона")
        self._bg_sheet_check.setChecked(True)
        self._bg_sheet_check.setEnabled(False)
        self._register_i18n(self._bg_sheet_check.setToolTip,
                            "Показать/скрыть простыню фона на 3D-спектрограмме")
        self._bg_sheet_check.toggled.connect(lambda _on: self._apply_bg_overlay_visibility())
        self._register_i18n(self._bg_sheet_check.setText, "Простыня фона")
        tb.addWidget(self._bg_sheet_check)
        self._bg_curve_check = QtWidgets.QCheckBox("Фон среза")
        self._bg_curve_check.setChecked(True)
        self._bg_curve_check.setEnabled(False)
        self._register_i18n(self._bg_curve_check.setToolTip,
                            "Показать/скрыть кривую фона в окне среза")
        self._bg_curve_check.toggled.connect(lambda _on: self._apply_bg_overlay_visibility())
        self._register_i18n(self._bg_curve_check.setText, "Фон среза")
        tb.addWidget(self._bg_curve_check)
        # Задача #145: раздельный стиль простыни образца и фона (палитра/однотонный/каркас)
        _lab_ss = QtWidgets.QLabel("  Стиль обр.: ")
        self._register_i18n(_lab_ss.setText, "  Стиль обр.: ")
        tb.addWidget(_lab_ss)
        self._smp_style_combo = CycleButton()
        for _si, (label, key) in enumerate(
                (("Палитра", "palette"), ("Однотонный", "solid"), ("Каркас", "wire"))):
            self._smp_style_combo.addItem(tr(label), key)   # Задача #169
            self._register_i18n(
                lambda s, i=_si: self._smp_style_combo.setItemText(i, s), label)
        self._register_i18n(self._smp_style_combo.setToolTip, "Стиль простыни образца")
        self._smp_style_combo.currentIndexChanged.connect(self._on_surface_style_changed)
        tb.addWidget(self._smp_style_combo)
        _lab_bs = QtWidgets.QLabel("  Стиль фона: ")
        self._register_i18n(_lab_bs.setText, "  Стиль фона: ")
        tb.addWidget(_lab_bs)
        self._bg_style_combo = CycleButton()
        for _bi, (label, key) in enumerate(
                (("Палитра", "palette"), ("Однотонный", "solid"), ("Каркас", "wire"))):
            self._bg_style_combo.addItem(tr(label), key)   # Задача #169
            self._register_i18n(
                lambda s, i=_bi: self._bg_style_combo.setItemText(i, s), label)
        self._register_i18n(self._bg_style_combo.setToolTip, "Стиль простыни фона")
        self._bg_style_combo.currentIndexChanged.connect(self._on_bg_style_changed)
        tb.addWidget(self._bg_style_combo)
        # Изолинии (Задача 20) ВРЕМЕННО отключены в UI: вернём после реализации поиска,
        # идентификации пиков и подгонки их чистыми гауссианами. Механизм контуров в
        # HeatmapPanel (set_contours_enabled / set_contour_levels) сохранён и покрыт тестами;
        # обработчики _on_contours_toggled / _on_contour_levels_changed оставлены для возврата.
        # Задача #55: регулировки усиление/гамма/отсечка/сглаживание/освещение перенесены из
        # тулбара на отдельную панель-рукоятки (док «Регулировки отображения», см. __init__).
        # Задача #51: вернуть все настройки отображения к значениям по умолчанию
        self._reset_btn = QtWidgets.QPushButton(tr("Сброс"))
        self._register_i18n(self._reset_btn.setText, "Сброс")   # Задача #169
        self._register_i18n(self._reset_btn.setToolTip,
                            "Вернуть настройки отображения к значениям по умолчанию")
        self._reset_btn.clicked.connect(self._on_reset_display)
        tb.addWidget(self._reset_btn)
        self._apply_colormap("jet")            # #178-fix2: применить палитру Jet к view3d/heatmap при старте

    @QtCore.Slot()
    def _on_reset_display(self) -> None:
        """Задача #51: сброс настроек отображения к умолчанию. Каждый контрол ставится в своё
        дефолтное значение; Qt шлёт valueChanged/currentIndexChanged/toggled только при реальном
        изменении, и штатный обработчик применяет дефолт на все панели (2D/3D/срезы)."""
        self._z_combo.setCurrentIndex(2)      # log
        self._apply_colormap("jet")            # Задача #102/#177: палитра -> Jet (дефолт)
        self._unit_combo.setCurrentIndex(1)   # cps (Задача #53 — дефолт)
        self._tunit_combo.setCurrentIndex(0)  # Задача #64: единицы времени — секунды (дефолт)
        self._axes_check.setChecked(True)     # оси видимы
        self._hl_check.setChecked(False)      # подсветка выкл
        self._floor_check.setChecked(False)   # Задача #150: подложка скрыта (дефолт; было вкл #76)
        self._surface_check.setChecked(True)  # Задача #143: простыня образца видима (дефолт)
        self._bg_sheet_check.setChecked(True)  # Задача #142: элементы наложения видимы (дефолт)
        self._bg_curve_check.setChecked(True)
        self._smp_style_combo.setCurrentIndex(0)  # Задача #145: стили простыней — палитра (дефолт)
        self._bg_style_combo.setCurrentIndex(0)
        # Задача #55: регулировки (усиление/гамма/отсечка/сглаживание/освещение) живут на
        # панели-рукоятках; сброс к дефолтам + включение всех рядов/общего — одним вызовом.
        self._adjust.reset_all()

    @QtCore.Slot(bool)
    def _on_axes_toggled(self, on: bool) -> None:
        """Переключатель подписей делений осей 3D (Задача 14)."""
        self._view3d.set_axis_labels_visible(on)

    @QtCore.Slot(bool)
    def _on_floor_toggled(self, on: bool) -> None:
        """Задача #76/#222: показать/скрыть подложку (3D: дно рельефа; 2D: нижний диапазон LUT)."""
        self._view3d.set_floor_visible(on)
        self._heatmap.set_floor_visible(on)

    @QtCore.Slot(bool)
    def _on_surface_toggled(self, on: bool) -> None:
        """Задача #143: показать/скрыть простыню образца (основной 3D-рельеф)."""
        self._view3d.set_surface_visible(on)

    @QtCore.Slot(int)
    def _on_surface_style_changed(self, _idx: int) -> None:
        """Задача #145: стиль простыни образца (палитра/однотонный/каркас)."""
        self._view3d.set_surface_style(self._smp_style_combo.currentData() or "palette")

    @QtCore.Slot(int)
    def _on_bg_style_changed(self, _idx: int) -> None:
        """Задача #145: стиль простыни фона (палитра/однотонный/каркас)."""
        self._view3d.set_bg_sheet_style(self._bg_style_combo.currentData() or "palette")

    @QtCore.Slot(int)
    def _on_time_unit_changed(self, _idx: int) -> None:
        """Единицы оси времени 3D-сетки и 2D-карты: с / мин / ч (Задача #64/#207)."""
        unit = self._tunit_combo.currentData() or "с"
        self._view3d.set_time_unit(unit)
        self._heatmap.set_time_unit(unit)
        self._device_data.set_time_unit(unit)   # Задача #UI-238: вкладка «Прибор» синхронно

    @QtCore.Slot(bool)
    def _on_abs_time_toggled(self, on: bool) -> None:
        """Задача #UI-243: переключить ВСЕ шкалы времени между смещением от начала записи и
        фактическими датой/временем (2D-карта, нижний график срезов, оси 3D)."""
        self._view3d.set_absolute_time(on)
        self._heatmap.set_absolute_time(on)
        self._slices.set_absolute_time(on)

    @QtCore.Slot(int)
    def _on_unit_changed(self, _idx: int) -> None:
        """Глобальные единицы графиков: отсчёты / отсч-в-секунду (Задача #44). Веером на все
        панели; 3D/2D пересчитываются от исходника, поэтому переразмещаем плоскости сечений."""
        mode = self._unit_combo.currentData() or "counts"
        self._view3d.set_unit_mode(mode)
        self._heatmap.set_unit_mode(mode)
        self._slices.set_unit_mode(mode)
        self._sections.emit_all()  # 3D-поверхность пересоздана — переразместить плоскости

    @QtCore.Slot(int)
    def _on_analytics_slice(self, i: int) -> None:
        """Клик по точке проекции (Задача 26) -> показать срез в панели срезов и поднять её док."""
        self._slices.show_time_slice(int(i))
        self._slices_dock.raise_()
        self._slices_dock.show()

    @QtCore.Slot()
    def _on_bg_select(self) -> None:
        """Задача #96: открыть диалог выбора фона; вычислить поканальный фон (cps) и применить."""
        if self._sg is None:
            self.statusBar().showMessage(tr("Сначала откройте файл, затем выбирайте фон."))
            return
        sg = self._sg
        # Задача #148: диапазон между секущими плоскостями Времени предзаполняет поля срезов
        dlg = BackgroundDialog(self._sg.n_slices, self._sg.time_offsets_s, self,
                               plane_range=self._view3d.time_plane_range())
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        if self._sg is not sg:                    # диапазон срезов выбран для другого файла
            self._warn_file_changed(tr("Выбор фона"))
            return
        try:
            bg = self._compute_background(dlg.result_spec())
        except Exception as exc:
            QtWidgets.QMessageBox.warning(self, tr("Выбор фона"), f"{type(exc).__name__}: {exc}")
            return
        if bg is None:
            return
        self._bg_cps = bg
        self._slices.set_background(bg, self._bg_raw)   # Задача #139: сырой блок для «лохматого» оверлея
        self._view3d.set_background_sheet(bg, self._bg_raw)   # #98/#140: простыня из сырого окна
        self._act_bg_overlay.setEnabled(True)
        self._act_bg_subtract.setEnabled(True)
        self._redistribute()
        self.statusBar().showMessage(tr("Фон выбран. Доступны «Наложение» и «Вычет»."))


    def _compute_background(self, spec):
        """Задача #96: спецификация диалога -> поканальный фон (cps), выровненный по текущему файлу.
        Задача #139: для range-источника сташим сырой блок отсчётов+живого времени (self._bg_raw),
        по нему оверлей окна срезов строит фон, «лохматый как образец» (background_window_like)."""
        if spec and spec[0] == "range":
            lo = max(0, int(spec[1])); hi = min(self._sg.n_slices, int(spec[2]))
            # Задача #149: сырые срезы участка транслируются (копируются) на всю шкалу времени;
            # фаза lo — срезы внутри участка клонируют сами себя (самовычет участка = 0, #147).
            self._bg_raw = tile_background_block(
                self._sg.counts[lo:hi],
                np.asarray(self._sg.live_time_s, dtype=np.float64)[lo:hi],
                self._sg.n_slices, phase=lo)
            return background_from_range(self._sg, spec[1], spec[2])
        if spec and spec[0] == "file":
            target = self._sg
            bg_sg = load_spectrogram(spec[1])
            if len(getattr(bg_sg, "grid_options", {})) > 1:
                key = self._choose_grid(bg_sg.grid_options)
                if key is None or self._sg is not target:
                    return None
                if key != bg_sg.grid_key:
                    bg_sg = load_spectrogram(spec[1], grid_key=key)
            report = getattr(bg_sg, "integrity_report", None) or {}
            if (report.get("status") in ("corrupt", "partial")
                    or report.get("hdr_crc_ok") is False
                    or getattr(bg_sg, "source_incomplete", False)):
                raise ValueError(tr("Файл фона повреждён или прочитан не полностью. Прежний фон сохранён."))
            bg_sg = bg_sg.trimmed_channels(1)
            # Задача #141: энергосетка файла-фона совпадает с целью (тот же прибор/файл) ->
            # сырой блок годен поканально, фон строится «лохматым как образец» и в срезах (#139),
            # и на простыне 3D (#140). Иная сетка -> сырой матч не строим (гладкий bg_cps).
            e_bg = np.asarray(bg_sg.energies(), dtype=np.float64)
            e_t = np.asarray(self._sg.energies(), dtype=np.float64)
            if e_bg.size == e_t.size and np.allclose(e_bg, e_t):
                # Задача #149: файл-фон другой длины по времени -> транслируем на шкалу цели
                self._bg_raw = tile_background_block(
                    bg_sg.counts, bg_sg.live_time_s, self._sg.n_slices)
            else:
                self._bg_raw = None
            return background_from_spectrogram(bg_sg, self._sg)
        raise ValueError("неизвестный источник фона")

    @QtCore.Slot(bool)
    def _on_bg_overlay_toggled(self, on: bool) -> None:
        """Задача #96: наложение фона на спектр среза (панель срезов) и «простыню» на 3D (#98).
        Задача #142: тумблеры тулбара активны только в режиме наложения."""
        self._bg_overlay = bool(on)
        self._bg_sheet_check.setEnabled(self._bg_overlay)
        self._bg_curve_check.setEnabled(self._bg_overlay)
        self._apply_bg_overlay_visibility()

    def _apply_bg_overlay_visibility(self) -> None:
        """Задача #142: элемент наложения виден, когда включён режим «Наложение фона»
        И его тумблер на тулбаре («Простыня фона» — 3D, «Фон среза» — окно среза)."""
        self._slices.set_background_overlay(
            self._bg_overlay and self._bg_curve_check.isChecked())
        self._view3d.set_background_sheet_visible(
            self._bg_overlay and self._bg_sheet_check.isChecked())   # Задача #98

    @QtCore.Slot(bool)
    def _on_bg_subtract_toggled(self, on: bool) -> None:
        """Задача #96: вычет фона из всего водопада (3D/2D/срез); отрицательное -> 0."""
        self._bg_subtract = bool(on)
        self._redistribute()

    @QtCore.Slot(bool)
    def _on_eff_norm_toggled(self, on: bool) -> None:
        """Задача #156: вкл/выкл нормализации водопада по эффективности регистрации ε(E)."""
        self._eff_normalize = bool(on)
        self._redistribute()

    def _on_eff_load(self) -> None:
        """Задача #156: загрузка кривой эффективности из файла (.efr/.efa LSRM, .json,
        двухколоночный текст). Ошибка парсинга — предупреждение, кривая не меняется."""
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, tr("Загрузить кривую эффективности…"), "",
            tr("Кривые эффективности (*.efr *.efa *.csv *.txt *.json);;Все файлы (*)"))
        if not path:
            return
        try:
            self._eff_curve = load_efficiency_curve(path)
        except Exception as exc:
            QtWidgets.QMessageBox.warning(
                self, tr("Кривая эффективности"),
                tr("Не удалось загрузить кривую эффективности:") + f"\n{exc}")
            return
        self._update_eff_info()
        if self._eff_normalize:
            self._redistribute()

    def _update_eff_info(self) -> None:
        """#156 + #MENU-5: имя текущей кривой ε(E) — постоянный QLabel в статусбаре
        (было disabled-пункт в меню «Анализ»)."""
        lbl = getattr(self, "_eff_info_label", None)
        if lbl is None:
            lbl = QtWidgets.QLabel(self)
            self.statusBar().addPermanentWidget(lbl)
            self._eff_info_label = lbl
        # #I18N-1: имя штатной кривой тоже через tr() — у неё есть паспортное EN-имя
        # (Gamma-1S-NB1, см. awf/analysis/efficiency.py). Имя кривой, загруженной
        # оператором из файла, перевода не имеет и вернётся как есть (fallback).
        lbl.setText(tr("Кривая:") + f" {tr(self._eff_curve.name)}")

    @QtCore.Slot(bool)
    def _on_dose_toggled(self, on: bool) -> None:
        """Задача #104: переключатель оверлея мощности дозы (RadiaCode .rcspg)."""
        self._slices.set_dose_overlay(on)

    @QtCore.Slot(bool)
    def _on_peaks_toggled(self, on: bool) -> None:
        """Задача #110/#111: переключатель поиска фотопиков на 3D-водопаде.
        При включении также заполняет панель «Найденные пики» (#111)."""
        self._view3d.set_peak_search(on)
        self._refresh_peaks_panel()

    @QtCore.Slot(float)
    def _on_peaks_sigma_changed(self, sigma: float) -> None:
        """Задача #111/#114: изменение σ из PeaksPanel → пересчитать view3d + обновить панель."""
        self._view3d.set_peak_sigma(sigma)
        self._refresh_peaks_panel()

    def _refresh_peaks_panel(self) -> None:
        """Задача #111: обновить PeaksPanel результатами из view3d._found_peaks().
        Задача #123: попутно показать временно́е окно поиска (весь файл: N срезов, T).
        Задача #127: те же найденные пики скормить модулю идентификации нуклидов."""
        peaks = self._view3d._found_peaks()
        self._peaks_panel.set_peaks(peaks)
        sg = self._sg
        # Задача #130: та же авто-модель FWHM(E) (#120), что и у детектора пиков, — окно
        # матчинга идентификации по РЕАЛЬНОЙ ширине детектора, а не по грубому дефолту.
        fwhm_model = None
        if sg is not None:
            counts = np.asarray(sg.total_spectrum(), dtype=np.float64)
            energies = np.asarray(sg.energies(), dtype=np.float64)
            fwhm_model = auto_calibrate_fwhm_model(counts, energies)
        self._nuclides.show_candidates(peaks, fwhm_model=fwhm_model)
        if sg is not None:
            total = float(np.asarray(sg.real_time_s, dtype=np.float64).sum())
            self._peaks_panel.set_window_info(int(sg.n_slices), total)
        else:
            self._peaks_panel.set_window_info(None, None)

    def _warn_file_changed(self, title: str) -> None:
        """Пока было открыто модальное окно, загрузился другой файл: действие к нему не применяем."""
        QtWidgets.QMessageBox.warning(
            self, title, tr("Пока было открыто окно, загрузился другой файл. Действие не выполнено, повторите его."))

    def _open_calibration_dialog(self) -> None:
        """Задача #215: диалог перекалибровки, пресеты + импорт найденных пиков."""
        if self._sg is None:
            QtWidgets.QMessageBox.information(self, tr("Калибровка по пикам"),
                                              tr("Сначала откройте файл спектрограммы."))
            return
        sg = self._sg                             # файл, для которого открыто окно
        coeffs = list(self._sg.calibration.coeffs)
        n_ch = int(self._sg.counts.shape[1])
        found = self._view3d._found_peaks() or []
        dlg = CalibrationDialog(current_coeffs=coeffs, n_channels=n_ch,
                                found_peaks=list(found), parent=self)
        dlg.calibrationApplied.connect(lambda coeffs: self._apply_calibration_for(sg, coeffs))
        dlg.exec()

    def _apply_calibration_for(self, sg, new_coeffs) -> None:
        """Применить шкалу из окна калибровки, только если на экране всё тот же файл."""
        if self._sg is not sg:
            self._warn_file_changed(tr("Калибровка по пикам"))
            return
        self._apply_new_calibration(new_coeffs)

    def _apply_new_calibration(self, new_coeffs) -> None:
        """Задача #215: заменить Calibration и пере-отрисовать всё окно."""
        if self._sg is None:
            return
        self._sg.calibration = Calibration(
            coeffs=np.asarray(list(new_coeffs), dtype=np.float64))
        self._redistribute(reset=False)
        self._refresh_peaks_panel()

    def _save_as_aswf(self) -> None:
        """Задача #216: сохранить спектрограмму в один .aswf с текущей калибровкой."""
        if self._sg is None:
            QtWidgets.QMessageBox.information(self, tr("Сохранить как"),
                                              tr("Сначала откройте файл спектрограммы."))
            return
        snapshot = (self._sg, self._sg_full)      # что на экране сейчас: за время диалога может загрузиться другой файл
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Сохранить как"), "", "AtomSpectra waterfall (*.aswf)")
        if not path:
            return
        self._do_save_as_aswf(path, snapshot)

    def _do_save_as_aswf(self, path: str, snapshot=None) -> None:
        """Задача #216: физическая запись .aswf + статус-бар."""
        from awf.io.aswf7_io import save_aswf7
        sg, sg_full = snapshot or (self._sg, self._sg_full)
        try:
            if not path.lower().endswith(".aswf"):
                # Диалог проверял другое имя. Уточняем замену для конечного пути.
                path += ".aswf"
                try:
                    Path(path).lstat()
                except FileNotFoundError:
                    pass
                else:
                    buttons = QtWidgets.QMessageBox.StandardButton
                    reply = QtWidgets.QMessageBox.question(
                        self, tr("Сохранить как"),
                        tr("Заменить существующий файл?") + "\n" + path,
                        buttons.Yes | buttons.No, buttons.No)
                    if reply != buttons.Yes:
                        return
            sg_full.calibration = sg.calibration
            save_aswf7(path, sg_full)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, tr("Сохранить как"),
                                           tr("Ошибка сохранения: ") + str(e))
            return
        self._overview_ctl.after_save(sg_full)   # обзор и участок — один источник: сверка по новому содержимому
        self.statusBar().showMessage(tr("Сохранено: ") + path, 5000)

    def _export_spectrum(self) -> None:
        """Задача #217: диалог выбора формата экспорта агрегированного спектра."""
        if self._sg is None:
            QtWidgets.QMessageBox.information(self, tr("Экспорт спектра"),
                                              tr("Сначала откройте файл спектрограммы."))
            return
        snapshot = (self._sg, self._export_time_range())   # снимок до диалога
        flt = "BecqMoni XML (*.xml);;LSRM (*.spe);;InterSpec/ANSI N42 (*.n42)"
        path, sel = QtWidgets.QFileDialog.getSaveFileName(
            self, tr("Экспорт спектра"), "", flt)
        if not path:
            return
        fmt = self._detect_export_fmt(path, sel)
        if not path.lower().endswith("." + fmt):
            path += "." + fmt
        self._do_export_spectrum(path, fmt, snapshot)


    @staticmethod
    def _detect_export_fmt(path: str, sel: str) -> str:
        """Задача #226: BecqMoni XML + LSRM бинарный SPE + InterSpec N42."""
        low = path.lower()
        if low.endswith(".xml"):
            return "xml"
        if low.endswith(".spe"):
            return "spe"
        if low.endswith(".n42"):
            return "n42"
        if "xml" in sel.lower() or "becqmoni" in sel.lower():
            return "xml"
        if "*.spe" in sel.lower() or "lsrm" in sel.lower():
            return "spe"
        return "n42"

    def _export_time_range(self):
        """Задача #UI-253: промежуток срезов [t_lo, t_hi) для экспорта = то, что показано в окне срезов:
        выборка (roi) или один срез; без сечений (интегральный вид) — None, то есть вся запись."""
        if not self._act_export_sel.isChecked():
            return None
        mode = getattr(self._slices, "_view_mode", ("integral",))
        n = self._sg.n_slices
        if mode[0] == "roi":
            lo, hi = max(0, int(mode[1])), min(n, int(mode[2]))
        elif mode[0] == "slice":
            lo, hi = int(mode[1]), int(mode[1]) + 1
        else:
            return None
        return (lo, hi) if 0 <= lo < hi <= n else None

    def _do_export_spectrum(self, path: str, fmt: str, snapshot=None) -> None:
        """Задача #217: агрегировать спектрограмму → 1D-спектр, вызвать writer.
        Задача #UI-253: экспортируется выделенный участок (по срезам), без сечений — вся запись."""
        sg, rng = snapshot or (self._sg, self._export_time_range())
        assert sg is not None
        lo, hi = rng if rng is not None else (0, sg.n_slices)
        spec = np.asarray(sg.sum_spectrum(lo, hi)).astype(np.int64)
        lt = float(np.asarray(sg.live_time_s, dtype=np.float64)[lo:hi].sum())
        rt = float(np.asarray(sg.real_time_s, dtype=np.float64)[lo:hi].sum()) if sg.real_time_s is not None else lt
        cal = list(sg.calibration.coeffs) if sg.calibration is not None else None
        off = np.asarray(sg.time_offsets_s, dtype=np.float64)
        t_a = float(off[lo])   # интервал участка (с от начала записи) — в свойства файла, по реальным границам срезов
        # В обычной записи конец участка задаёт следующая граница среза.
        # После отбора сетки за последним срезом могут идти чужие измерения.
        if hi < sg.n_slices and "grid_rows" not in (sg.integrity_report or {}):
            t_b = float(off[hi])
        else:
            durations = sg.real_time_s if sg.real_time_s is not None else sg.live_time_s
            t_b = float(off[hi - 1]) + float(durations[hi - 1])
        mea, name = self._export_interval_props(sg, lo, hi, t_a, t_b)
        end = mea + timedelta(seconds=t_b - t_a) if mea is not None else None
        try:
            self._write_spectrum(path, fmt, spec, lt, rt, cal, mea_time=mea, name=name, end_time=end)
        except Exception as e:
            QtWidgets.QMessageBox.critical(self, tr("Экспорт спектра"),
                                           tr("Ошибка экспорта: ") + str(e))
            return
        part = f" [{lo}:{hi}]" if rng is not None else ""
        self.statusBar().showMessage(tr("Экспорт: ") + path + part, 5000)

    def _export_interval_props(self, sg, lo, hi, t_a, t_b):
        """Задача #UI-253: свойства файла экспорта — начало участка в абсолютном времени (если у записи есть t0)
        и название с интервалом срезов и секунд от начала записи."""
        mea = None
        if getattr(sg, "t0_iso", None):
            try:
                t0 = datetime.fromisoformat(str(sg.t0_iso).replace("Z", "+00:00"))
                if t0.tzinfo is None:
                    t0 = t0.replace(tzinfo=timezone.utc)   # без зоны — UTC, как в загрузчиках
                mea = t0 + timedelta(seconds=t_a)
            except ValueError:
                mea = None
        stem = Path(str(getattr(self, "_path", "") or "")).stem or "waterfall-viewer export"
        whole = lo == 0 and hi == sg.n_slices
        part = "" if whole else f" [slices {lo}:{hi}, t={t_a:.1f}..{t_b:.1f} s]"
        return mea, stem + part

    @staticmethod
    def _write_spectrum(path, fmt, spec, lt, rt, cal, mea_time=None, name=None, end_time=None):
        """Задача #226: диспетчер записи в xml (BecqMoni) / spe (LSRM бинарный) / n42."""
        if fmt == "xml":
            from awf.io.becqmoni_writer import write_becqmoni_xml
            kw = {"sample_name": name} if name else {}
            write_becqmoni_xml(path, spec, live_time_s=lt, real_time_s=rt, calibration=cal, mea_time=mea_time,
                               end_time=end_time, **kw)
        elif fmt == "spe":
            from awf.io.spe_writer import write_spe
            if mea_time is not None and mea_time.tzinfo is not None:
                mea_time = mea_time.astimezone(timezone.utc)   # SPE без зоны: пишем UTC, как по умолчанию
            write_spe(path, spec, live_time_s=lt, real_time_s=rt, calibration=cal, mea_time=mea_time)
        else:
            from awf.io.n42_writer import write_n42
            write_n42(path, spec, live_time_s=lt, real_time_s=rt, calibration=cal, mea_time=mea_time)

    @QtCore.Slot(float)
    def _on_segment_recompute(self, pen_factor: float = 2.0) -> None:
        """Задача #131: пересчитать сегментацию записи по времени + посегментную ID нуклидов.
        Модель FWHM(E) строится раз по суммарному спектру (разрешение от времени не зависит)
        и переиспользуется во всех сегментах."""
        sg = self._sg
        if sg is None:
            self._segments_panel.clear_segments()
            return
        counts = np.asarray(sg.total_spectrum(), dtype=np.float64)
        energies = np.asarray(sg.energies(), dtype=np.float64)
        fwhm_model = auto_calibrate_fwhm_model(counts, energies)
        if self._overview_ctl.compressed():   # сегменты по блокам строк отличались бы от полного разрешения
            self._segments_panel.clear_segments()
            return
        segs = segment_by_time(sg, pen_factor=float(pen_factor))
        sidents = identify_segments(sg, self._nuclides.library(), segs, fwhm_model=fwhm_model)
        self._segments_panel.set_segments(sidents)
        self._view3d.set_segment_bounds(segs)   # Задача #172: границы для посегментного сглаживания

    def _on_segments_action(self) -> None:
        """Задача #131: пункт меню «Сегментация по времени…» — показать док и пересчитать."""
        if self._overview_ctl.refuse(tr("Сегментация по времени…")):
            return
        self._segments_dock.show()
        self._segments_dock.raise_()
        self._segments_panel._on_recompute()   # эмит recomputeRequested(pen_factor)

    def _analysis_spectrogram(self):
        """Задача #158: аналитическая спектрограмма — вычет фона (#96/#147) БЕЗ нормализации
        по эффективности (#156). Поиск пиков и идентификация работают ТОЛЬКО по ней:
        Currie-порог предполагает пуассонову статистику (var=N), а после умножения на
        ε_ref/ε(E) дисперсия растёт как f² — на реальном файле это дало 10 ложных пиков
        >1700 кэВ; identify_peaks сам вносит ε-поправку в интенсивности линий (#130),
        нормализация входа = двойная коррекция (Th-232 терял все матчи, K-40 падал
        ниже порога 0.30)."""
        sg = self._sg
        if self._bg_subtract and self._bg_cps is not None and sg is not None:
            sg = subtract_background(sg, self._bg_cps, self._bg_raw)
        return sg

    def _active_spectrogram(self):
        """Задача #96: активная спектрограмма для ОТОБРАЖЕНИЯ 3D/2D/срезов — с вычтенным
        фоном, если вычет включён и фон задан. Задача #147: сырой блок _bg_raw — поячеечный
        вычет. Задача #156: нормализация ε(E) — ПОСЛЕ вычета фона (фон и образец сняты одним
        детектором, вычитать надо в сырых отсчётах). Задача #158: нормализация — только
        отображение; анализ (пики/ID) берёт _analysis_spectrogram()."""
        sg = self._analysis_spectrogram()
        if self._eff_normalize and sg is not None:
            sg = apply_efficiency(sg, self._eff_curve)
        return sg

    def _redistribute(self, *, reset: bool = False) -> None:
        """Задача #96: раздать активную спектрограмму в 3D/2D/срезы (аналитика — всегда на
        исходных данных). Порядок как в _on_loaded: срезы -> карта (она шлёт roiChanged).

        Задача #138 (решение оператора: «вычитай сырые данные поканально, ничего не усредняй»):
        3D, 2D и срезы получают ОДНУ И ТУ ЖЕ активную спектрограмму — прямой знаковый поканальный
        вычет сырых данных (subtract_background, #134). Посегментное усреднение (#137) и гейт 3σ
        (#136) из проводки 3D/2D убраны: способ отображения везде одинаков, вычет — как есть.

        Задача #161: reset=True — только для НОВОГО файла (_on_loaded), полный сброс окна срезов
        (set_spectrogram). Для toggle фона/нормализации (bg-select/subtract/eff-norm/eff-load)
        reset=False (дефолт) — update_spectrogram() сохраняет текущий вид (срез/ROI/интеграл) и
        зум; раньше любой такой toggle «ломал» окно срезов, перескакивая на интегральный спектр."""
        sg = self._active_spectrogram()               # #138: поканальный вычет #134 (или сырые данные)
        if sg is None:
            return
        # Задача #158: view3d получает и аналитический источник (без ε-нормализации) —
        # для _found_peaks (пики/ID) и пуассоновой маски гребней (#152 _z_counts_int).
        self._view3d.set_spectrogram(sg, analysis_sg=self._analysis_spectrogram(), raw=self._sg)   # #UI-245
        if reset:
            self._slices.set_spectrogram(sg)
        else:
            self._slices.update_spectrogram(sg)
        self._heatmap.set_spectrogram(sg, raw=self._sg)   # #UI-244: признак бедной статистики — по сырым отсчётам
        self._sections.emit_all()
        self._refresh_peaks_panel()   # Задача #111: обновить панель пиков после ре-рендера

    def _reset_background(self) -> None:
        """Задача #96: сброс фона при загрузке нового файла — снять кривую/вычет и обесточить
        пункты меню «Наложение/Вычет фона» (на новых данных старый фон бессмыслен)."""
        self._bg_cps = None
        self._bg_raw = None                # Задача #139: снять сырой фоновый блок
        self._bg_subtract = False
        self._bg_overlay = False
        self._slices.set_background(None)
        self._slices.set_background_overlay(False)
        self._view3d.set_background_sheet(None)            # Задача #98: снять «простыню» фона
        self._view3d.set_background_sheet_visible(False)
        for act in (getattr(self, "_act_bg_overlay", None), getattr(self, "_act_bg_subtract", None)):
            if act is None:
                continue
            act.blockSignals(True)
            act.setChecked(False)
            act.setEnabled(False)
            act.blockSignals(False)
        # Задача #142: тумблеры видимости наложения — в дефолт (показывать) и погасить
        for chk in (getattr(self, "_bg_sheet_check", None), getattr(self, "_bg_curve_check", None)):
            if chk is None:
                continue
            chk.blockSignals(True)
            chk.setChecked(True)
            chk.setEnabled(False)
            chk.blockSignals(False)

    @QtCore.Slot(bool)
    def _on_contours_toggled(self, on: bool) -> None:
        """Переключатель изолиний на 2D-карте (Задача 20)."""
        self._heatmap.set_contours_enabled(on)

    @QtCore.Slot(int)
    def _on_contour_levels_changed(self, n: int) -> None:
        """Число уровней изолиний на 2D-карте (Задача 20)."""
        self._heatmap.set_contour_levels(int(n))

    @QtCore.Slot(bool)
    def _on_highlight_toggled(self, on: bool) -> None:
        """Переключатель режима подсветки выбранных пиков (Задача 18): база глушится в 3D и 2D,
        столбцы выбранных энергий нуклидов выделяются."""
        self._view3d.set_highlight_enabled(on)
        self._heatmap.set_highlight_enabled(on)
        self._sections.emit_all()  # 3D-поверхность пересоздана — переразместить плоскости

    @QtCore.Slot()
    def _open_palette_dialog(self) -> None:
        """Задача #102: окно «Цветовая палитра» с превью-градиентами; выбор применяется живьём."""
        dlg = PaletteDialog(self._cmap_name, self)
        dlg.selected.connect(self._apply_colormap)
        dlg.exec()

    def _apply_colormap(self, name: str) -> None:
        """Задача #102/#17: единая палитра для 2D-карты и 3D-поверхности (+переразместить сечения)."""
        self._cmap_name = name
        label = next((l for k, l, _ in COLORMAPS if k == name), name)
        self._cmap_btn.setText(label)
        self._view3d.set_colormap(name)
        self._heatmap.set_colormap(name)
        self._sections.emit_all()  # 3D-поверхность пересоздана — переразместить плоскости

    @QtCore.Slot()
    def _on_adjust_changed(self) -> None:
        """Задача #55: единый обработчик панели регулировок. Берёт эффективные значения
        (с учётом per-row и общего bypass) и применяет только изменившиеся группы — стоимость
        на один поворот ручки та же, что у прежних отдельных слайдеров (Задачи 16/IV-R4/#46)."""
        v = self._adjust.values()
        last = self._adj_last
        if (v["gain"] != last["gain"] or v["gamma"] != last["gamma"]
                or v["clip"] != last["clip"]):
            gain, gamma = v["gain"] / 100.0, v["gamma"] / 100.0
            clip = (0.0, float(v["clip"]))
            self._heatmap.set_contrast(gain=gain, gamma=gamma, clip=clip)
            self._view3d.set_contrast(gain=gain, gamma=gamma, clip=clip)
        if v["smooth"] != last["smooth"]:
            r = int(v["smooth"])
            self._view3d.set_smoothing(r)
            self._heatmap.set_smoothing(r)
            self._slices.set_smoothing(r)
        if v["tsmooth"] != last.get("tsmooth", 0) or v["tsmooth_by_seg"] != last.get("tsmooth_by_seg", 0):
            self._view3d.set_t_smoothing(int(v["tsmooth"]), bool(v["tsmooth_by_seg"]))
            # Задача #174: первое включение «по сегм.» → авто-сегментация если ещё не было
            if int(v["tsmooth"]) > 0 and v["tsmooth_by_seg"] and not self._view3d.has_segments:
                self._on_segment_recompute()
        if v["light"] != last["light"]:
            self._view3d.set_light_intensity(v["light"] / 100.0)
        if v["tbin"] != last["tbin"]:                       # Задача #UI-234: масштаб оси t (0 в центре)
            self._view3d.set_x_stretch(_tbin_mult(v["tbin"]))
        self._adj_last = v
        self._sections.emit_all()  # 3D-поверхность могла пересоздаться — переразместить плоскости

    @QtCore.Slot()
    def _on_z_scale_changed(self) -> None:
        mode = self._z_combo.currentData()
        self._view3d.set_z_scale(mode)
        self._heatmap.set_z_scale(mode)
        # после перестроения поверхности — обновить позиции/подписи секущих плоскостей
        self._sections.emit_all()

    @QtCore.Slot(str, int, float, bool)
    def _on_plane_changed(self, axis: str, slot: int, frac: float, visible: bool) -> None:
        """Слайдер/чекбокс дока «Сечения» -> позиция секущей плоскости в 3D + подпись реального
        значения + синхронизация дока срезов (#38) и 2D-карты (#39) с выбранными сечениями."""
        self._view3d.set_plane(axis, slot, frac, visible)
        value, unit = self._view3d.plane_value(axis, frac)
        self._sections.set_value_label(axis, slot, f"{value:.1f} {tr(unit)}")
        state = self._view3d.active_plane_values()
        self._slices.sync_sections(state["time"], state["energy"])
        self._heatmap.set_section_markers(state["time"], state["energy"])

    @QtCore.Slot()
    def _open_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, tr("Открыть спектрограмму"), "",
            tr("Спектрограммы (*.n42 *.xml *.rcspg *.aswf *.txt);;N42 / XML (*.n42 *.xml);;"
               "RadiaCode (*.rcspg);;AtomSpectra (*.aswf);;AtomSpectra мобильная (*.txt);;"
               "Все файлы (*)"))
        if path:
            self.open_file(path)

    def open_file(self, path: str, max_slices: int | None = None, *, grid_key=None) -> None:
        """Запустить фоновую загрузку файла. UI остаётся отзывчивым."""
        self._cancel_load()
        self.statusBar().showMessage(f"{tr('Загрузка')}: {path} …")
        worker = self._loader = LoaderThread(path, max_slices=max_slices, parent=self, grid_key=grid_key)
        self._cancel_button.setText(tr("Отменить загрузку"))
        self._cancel_button.show()
        worker.preview.connect(self._show_preview)
        worker.loaded.connect(self._load_done)
        worker.failed.connect(self._load_error)
        worker.progress.connect(self._load_progress)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _cancel_load(self):
        if self._loader is not None:
            self._loader.requestInterruption()
            self._loader.preview_ready.set()
            self._loader = None
            self.statusBar().clearMessage()
        self._hide_preview()

    def _hide_preview(self):
        self._cancel_button.hide()
        if self._preview is not None:
            self._preview.hide()
            self._preview.deleteLater()
            self._preview = None

    @QtCore.Slot(object, object, bool)
    def _show_preview(self, image, extent, whole):
        if self.sender() is not self._loader or self._loader is None:
            return
        if self._preview is None:
            from awf.ui.load_preview import LoadPreview
            self._preview = LoadPreview(self, self._loader._path)
            self._preview.rejected.connect(self._cancel_load)
        self._preview.display(image, extent, whole)
        QtCore.QTimer.singleShot(0, self._loader.preview_ready.set)

    @QtCore.Slot(int, int)
    def _load_progress(self, done, total):
        if self._loader is not None and self.sender() is self._loader:
            pct = 100 * done // max(1, total)
            self.statusBar().showMessage(f"{tr('Загрузка')}: {self._loader._path} … {pct}%")
            if self._preview is not None:
                self._preview.progress.setRange(0, 100)
                self._preview.progress.setValue(pct)

    def _choose_grid(self, options):
        labels = [f"{i}. {n} {tr('каналов')} · {count} {tr('срезов')} · {coeff}"
                  for i, ((n, coeff), count) in enumerate(options.items(), 1)]
        label, ok = QtWidgets.QInputDialog.getItem(
            self, "ASWF", tr("Выберите сетку каналов и калибровку"), labels, 0, False)
        return list(options)[labels.index(label)] if ok else None

    @QtCore.Slot(object)
    def _load_done(self, sg):
        if self._loader is not None and self.sender() is self._loader:
            choose = self._loader.grid_key is None
            limit = self._loader._max_slices
            self._loader = None
            self._hide_preview()
            options = getattr(sg, "grid_options", {})
            if choose and len(options) > 1:
                key = self._choose_grid(options)
                if self._loader is not None:
                    return
                if key is None:
                    self.statusBar().clearMessage()
                    return
                if key != sg.grid_key:
                    self.open_file(sg.source_path, max_slices=limit, grid_key=key)
                    return
            self._on_loaded(sg)

    @QtCore.Slot(str)
    def _load_error(self, message):
        if self._loader is not None and self.sender() is self._loader:
            self._loader = None
            self._hide_preview()
            self._on_failed(message)

    @QtCore.Slot(object)
    def _on_loaded(self, sg, quiet: bool = False) -> None:
        # quiet=True — смена «обзор ↔ участок в полном разрешении» того же файла: без диалогов открытия
        self._overview_ctl.on_loaded(sg)
        # Замечание IV-R5: последний канал АЦП — мусор (переполнение); отбрасываем его единым
        # местом, чтобы все виды (2D/3D/срезы/ROI/идентификация) были консистентны.
        sg_full = sg                          # для «Сохранить как»: все каналы и поля источника
        sg = sg.trimmed_channels(1)
        self._sg_full, self._sg = sg_full, sg   # только вместе: экран и сохранение — один файл
        # порядок важен: сперва панель срезов получает данные, затем карта — её set_spectrogram
        # испускает roiChanged, который сразу нарисует срез по умолчанию.
        self._reset_background()              # Задача #96: новый файл -> сбросить фон/вычет
        # Задача #104: пункт «Мощность дозы» — только для RadiaCode .rcspg
        src = getattr(sg, "source_path", None) or ""
        is_rcspg = src.lower().endswith(".rcspg")
        act_dose = getattr(self, "_act_dose", None)
        if act_dose is not None:
            act_dose.setEnabled(is_rcspg)
            act_dose.blockSignals(True)
            act_dose.setChecked(is_rcspg)   # включаем по умолчанию для RadiaCode
            act_dose.blockSignals(False)
        compressed = self._overview_ctl.compressed()   # сжатый по времени обзор длинного файла
        self._analytics.set_spectrogram(None if compressed else sg)   # «Аналитика» (Задача 26): по срезам — только полное разрешение
        self._device_data.set_spectrogram(sg)   # «Прибор» (Задача #DATA-3) — доза/температура/GPS
        self._view3d._rows_compressed = compressed   # транзиентные пики (#113) — только в полном разрешении
        # 3D/2D/срезы + секущие плоскости под новую геометрию (через активную спектрограмму)
        self._redistribute(reset=True)   # Задача #161: новый файл -> полный сброс окна срезов
        self._overview_ctl.after_loaded()
        # Задача #104: после redistribute явно синхронизировать видимость дозы
        self._slices.set_dose_overlay(is_rcspg)
        # #178-fix1b: при загрузке нового файла авто-запустить сегментацию если tsmooth>0 и by_seg
        adj = self._adjust.values()
        if int(adj.get("tsmooth", 0)) > 0 and adj.get("tsmooth_by_seg", 0):
            self._on_segment_recompute()
        total = int(np.asarray(sg.counts).sum(dtype=np.int64))
        t0 = sg.t0_iso if sg.t0_iso else "—"
        src = sg.source_path if sg.source_path else "?"
        # Задача #DATA-1: отчёт целостности CRC32 (ASWF v4) в статус-строку + диалог при порче.
        integ = self._integrity_suffix(getattr(sg, "integrity_report", None))
        self.statusBar().showMessage(
            f"{src} — {tr('срезов')} {sg.n_slices} × {tr('каналов')} {sg.n_channels}; "
            f"t0={t0}; {tr('всего отсчётов')}={total}{integ}")
        if quiet:
            return
        # Задача #UI-236: полный отчёт целостности при каждом открытии (с кнопкой сохранения)
        IntegrityDialog.show_report(self, sg)
        # Замечания загрузки — последним действием: пока окно открыто, может догрузиться другой файл
        notes = getattr(sg_full, "load_notes", None)
        if notes:
            QtWidgets.QMessageBox.warning(self, tr("Открыть"), "\n".join(notes))

    @staticmethod
    def _integrity_suffix(rep: dict | None) -> str:
        """Короткий суффикс целостности для статус-строки (Задача #DATA-1)."""
        if not rep:
            return ""
        st = rep.get("status")
        if st == "ok":
            return f"; {tr('CRC32 OK')} ({rep.get('checked', 0)})"
        if st == "partial":
            total = f"/{rep['total']}" if rep.get("total") is not None else ""
            return f"; ⚠ {tr('Файл прочитан частично')} · {tr('проверено строк')}: {rep['checked']}{total}"
        if st == "corrupt":
            attempted = rep.get("attempted", rep.get("checked", 0))
            return f"; ⚠ {tr('CRC32: повреждено строк')} {rep.get('bad', 0)}/{attempted}"
        if st == "skipped_compressed":
            return f"; {tr('CRC32 пропущен (сжатый)')}"
        return ""

    def _show_integrity_report(self) -> None:
        """Задача #UI-236: показать отчёт целостности текущего файла (пункт меню «Файл»).
        Заменяет прежний warning-мессаджбокс #DATA-1 — corrupt-случай виден в самом отчёте."""
        sg = self._sg
        if sg is None:
            self.statusBar().showMessage(tr("Файл не загружен"))
            return
        IntegrityDialog.show_report(self, sg)

    @QtCore.Slot(str)
    def _on_failed(self, message: str) -> None:
        self.statusBar().showMessage(f"{tr('Ошибка загрузки')}: {message}")
        QtWidgets.QMessageBox.critical(self, tr("Ошибка загрузки"), message)

def main(argv: list[str] | None = None) -> int:
    """Точка входа. Необязательный первый аргумент — путь к файлу N42 для авто-открытия."""
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setOrganizationName(SETTINGS_ORG)     # Задача #40: дефолтные имена для QSettings()
    app.setApplicationName(SETTINGS_APP)
    win = MainWindow()
    win.show()
    if len(argv) > 1:
        candidate = argv[1]
        if Path(candidate).exists():
            win.open_file(candidate)
    return int(app.exec())
