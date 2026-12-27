"""ЗАГОТОВКА (работа отложена 16.12): PCA и k-means по разреженной матрице длинной записи.

Разреженного хранения в программе ещё нет, поэтому is_sparse_matrix всегда отвечает «нет»
и остальные функции не вызываются. План — viewer-autozoom-plan.md, раздел «Отложено 16.12».
"""
REFUSE_METHOD = "Метод требует всей матрицы сразу и на длинной записи недоступен"


def is_sparse_matrix(x) -> bool:
    return False


def _pending(*args, **kwargs):
    raise NotImplementedError("разреженный расчёт длинной записи ещё не реализован")


sparse_features = sparse_pca = sparse_kmeans = _pending
