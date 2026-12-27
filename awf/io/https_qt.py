"""HTTPS для urllib через Qt (TLS Windows, Schannel): в сборке OpenSSL нет (несовместим с GPL-2.0)."""

import email.message, io, urllib.error, urllib.request, urllib.response
from PySide6 import QtCore, QtNetwork


class QtHttpsHandler(urllib.request.BaseHandler):
    def https_open(self, req):
        # Schannel вместо OpenSSL
        QtNetwork.QSslSocket.setActiveBackend("schannel")
        manager = QtNetwork.QNetworkAccessManager()
        qreq = QtNetwork.QNetworkRequest(QtCore.QUrl(req.full_url))

        # Заголовки запроса
        for name, value in req.header_items():
            qreq.setRawHeader(name.encode(), value.encode())

        # Тело: нормализуем к bytes
        data = req.data
        if data is not None and not isinstance(data, (bytes, bytearray)):
            if hasattr(data, "read"):
                data = data.read()
            else:
                data = b"".join(data)
        # По умолчанию — form-encoded
        if data is not None and not req.has_header("Content-type"):
            qreq.setRawHeader(b"Content-Type", b"application/x-www-form-urlencoded")

        # Таймаут: getattr, т.к. атрибут может отсутствовать или быть заглушкой
        timeout = getattr(req, "timeout", None)
        if not isinstance(timeout, (int, float)):
            timeout = 30
        qreq.setTransferTimeout(int(timeout * 1000))

        # Отправка с реальным HTTP-методом
        method = req.get_method().encode()
        if data is None:
            reply = manager.sendCustomRequest(qreq, method)
        else:
            reply = manager.sendCustomRequest(qreq, method, QtCore.QByteArray(bytes(data)))

        # Синхронное ожидание (QEventLoop)
        loop = QtCore.QEventLoop()
        reply.finished.connect(loop.quit)
        if not reply.isFinished():
            loop.exec()

        # Статус / ошибка сети
        status = reply.attribute(QtNetwork.QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        failed = reply.error() != QtNetwork.QNetworkReply.NetworkError.NoError
        if status is None or (failed and status < 400):
            raise urllib.error.URLError(reply.errorString())

        # Заголовки ответа → email.message.Message
        headers = email.message.Message()
        # Qt сам распаковывает gzip, если мы не просили сжатие
        no_encoding = not req.has_header("Accept-encoding")
        for name, value in reply.rawHeaderPairs():
            key = bytes(name.data()).decode("latin-1")
            val = bytes(value.data()).decode("latin-1")
            k = key.lower()
            # Скрыть content-encoding/content-length, если Qt уже расширил тело
            if no_encoding and reply.hasRawHeader("Content-Encoding") and k in ("content-encoding", "content-length"):
                continue
            # Qt разделяет многозначные заголовки "\n" — раскладываем по частям
            for part in val.split("\n"):
                headers[key] = part

        # Тело и сборка ответа; 4xx/5xx не бросаем — HTTPErrorProcessor в build_opener сам обработает
        body = io.BytesIO(bytes(reply.readAll().data()))
        resp = urllib.response.addinfourl(body, headers, req.full_url, status)

        # Reason-фраза → resp.msg (у QByteArray нет decode, сначала bytes)
        reason = reply.attribute(QtNetwork.QNetworkRequest.Attribute.HttpReasonPhraseAttribute)
        if isinstance(reason, (bytes, QtCore.QByteArray)):
            resp.msg = bytes(reason).decode("latin-1")
        else:
            resp.msg = str(reason or "")

        return resp
