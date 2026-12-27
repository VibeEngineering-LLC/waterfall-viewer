"""ЗАГОТОВКА (работа отложена 16.12): кадр длинной записи под экран, дорожка счёта, метки всплесков.

План — viewer-autozoom-plan.md, раздел «Отложено 16.12». Пока карта работает прежним путём.
"""


class LongView:
    active = False   # длинный режим не включается, пока нет разреженного хранения

    def __init__(self, panel):
        self._panel = panel

    def retranslate(self) -> None:
        """Подписей пока нет."""


def _pending(*args, **kwargs):
    raise NotImplementedError("режим «Всплески» ещё не реализован")


dense_burst = no_data_blocks = _pending
