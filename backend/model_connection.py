"""Stateless text-only requests to a user-configured OpenAI-compatible service."""

import json
import os
import re
from urllib import error, request
from urllib.parse import urlsplit


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def chat(params, text):
    provider = params["provider"]
    base = params["baseURL"]
    key = params["apiKey"]
    model = params["model"]
    url = urlsplit(base)
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError("模型 API 網址無效。")
    if provider == "local":
        if url.scheme not in ("http", "https") or url.hostname not in ("127.0.0.1", "::1"):
            raise ValueError("本機模式須使用本機迴路位址。")
    elif provider != "cloud" or url.scheme != "https" or os.environ.get("ESUR_WORKBENCH_OFFLINE") == "1":
        raise ValueError("此環境不允許這項雲端連線。")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,159}", model):
        raise ValueError("模型 ID 無效。")
    if key and (not re.fullmatch(r"[!-~]{1,4096}", key) or key in text):
        raise ValueError("請使用設定欄位管理 API 金鑰。")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": model, "messages": [{"role": "user", "content": text}], "stream": False}
    outgoing = request.Request(base.rstrip("/") + "/chat/completions",
                               data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers)
    try:
        opener = request.build_opener(request.ProxyHandler({}), NoRedirect())
        with opener.open(outgoing, timeout=40) as response:
            raw = response.read(512_001)
    except error.HTTPError as exc:
        raise ValueError(f"模型服務回覆 HTTP {exc.code}。請核對網址、金鑰及模型 ID。") from None
    except (ValueError, OSError):
        raise ValueError("無法連線到指定模型服務，請核對服務是否啟動及 HTTPS 憑證。") from None
    if len(raw) > 512_000:
        raise ValueError("模型回覆過長。")
    try:
        reply = json.loads(raw)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise ValueError("端點未回傳相容的 Chat Completions 文字結果。") from None
    if not isinstance(reply, str) or not reply.strip():
        raise ValueError("模型沒有回傳文字，請確認模型支援文字問答。")
    if key and key in reply:
        raise ValueError("模型回覆含憑證，已攔截。")
    return {"reply": reply.strip(), "model": model}
