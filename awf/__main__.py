"""Точка входа приложения: python -m awf [путь/к/файлу.n42]."""
import urllib.request

from awf.ui.main_window import main


def _install_https() -> None:
    """В сборке модуль ssl исключён (GPL-2.0) — HTTPS берём из Qt."""
    try:
        import ssl  # noqa: F401
    except ImportError:
        from awf.io.https_qt import QtHttpsHandler
        urllib.request.install_opener(urllib.request.build_opener(QtHttpsHandler()))


if __name__ == "__main__":
    _install_https()
    raise SystemExit(main())
