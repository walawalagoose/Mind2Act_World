"""Dedicated per-trial gateway. Never record request text, images, credentials or model output."""

import hashlib
import json
import re
import ssl
import time
import threading
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def request_fields(obj, task):
    sy = obj.get("system", [])
    if isinstance(sy, str):
        sy = [{"text": sy}]
    tools = obj.get("tools", [])
    msg = obj.get("messages", [])
    body = json.dumps(msg, ensure_ascii=False)
    blocks = [v.get("text", "") for v in sy]
    return dict(
        model=obj.get("model"),
        params={
            k: obj[k]
            for k in ["temperature", "max_tokens", "top_p", "stream", "thinking", "output_config"]
            if k in obj
        },
        task_in_request=json.dumps(task.strip(), ensure_ascii=False)[1:-1] in body,
        image="image/png" in body or "image/jpeg" in body,
        clock_reminder="Budget reminder:" in body,
        clock_limit="The allotted working time has ended" in body,
        system=digest(blocks),
        system_parts=[digest(t) for t in blocks],
        system_without_billing=digest(
            [t for t in blocks if not t.lower().startswith("x-anthropic-billing-header")]
        ),
        tools=digest(tools),
        tool_names=[v.get("name") for v in tools],
        messages=len(msg),
    )


def result_fields(raw):
    result = {}
    for line in raw.splitlines():
        if not line.startswith((b"data:", b"{")):
            continue
        try:
            d = json.loads(line[5:].strip() if line.startswith(b"data:") else line)
            if not isinstance(d, dict):
                continue
            if d.get("type") == "error" or d.get("error"):
                result["api_error"] = str((d.get("error") or {}).get("type", "error"))[:48]
            m = d.get("message") if d.get("type") == "message_start" else d
            if not isinstance(m, dict):
                continue
            model = m.get("model")
            if model and re.fullmatch(r"[\w./-]+", model):
                result["returned"] = model
            if m.get("id") and m.get("model"):
                result["id_hash"] = digest(m["id"])
            for k, v in (m.get("usage") or {}).items():
                if k in [
                    "input_tokens",
                    "output_tokens",
                    "cache_creation_input_tokens",
                    "cache_read_input_tokens",
                ] and isinstance(v, int):
                    result[k] = max(v, result.get(k, 0))
            stop = (d.get("delta") or {}).get("stop_reason") or m.get("stop_reason")
            if stop:
                result["stop_reason"] = stop
            if d.get("type") == "message_stop":
                result["finished"] = True
            if d.get("type") == "content_block_start":
                b = d["content_block"]
                if b.get("type") == "tool_use":
                    result.setdefault("calls", []).append(b.get("name", ""))
        except (KeyError, ValueError, TypeError, AttributeError):
            pass
    return result


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_POST(self):
        path = self.path.split("?")[0]
        if path not in (
            "/anthropic/v1/messages",
            "/anthropic/v1/messages/count_tokens",
        ) or self.path.partition("?")[2] not in ("", "beta=true"):
            self.send_error(404)
            return
        if (
            self.headers.get("Authorization") != "Bearer " + self.server.token
            and self.headers.get("x-api-key") != self.server.token
        ):
            self.send_error(403)
            return
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 < size <= 64 * 1024**2 or self.headers.get("Transfer-Encoding"):
            self.send_error(413)
            return
        raw = self.rfile.read(size)
        obj = json.loads(raw)
        if obj.get("model") != self.server.model:
            self.send_error(403)
            return
        meta = request_fields(obj, self.server.instruction)
        meta.update(time=time.time(), path=path, status=0)
        h = {
            k: v
            for k, v in self.headers.items()
            if k.lower()
            not in (
                "host",
                "authorization",
                "x-api-key",
                "accept-encoding",
                "content-length",
                "connection",
                "transfer-encoding",
                "cookie",
                "proxy-authorization",
            )
        }
        h.update({"Accept-Encoding": "identity", "Authorization": "Bearer " + self.server.credential})
        c = http.client.HTTPSConnection("app.ppapi.ai", timeout=180, context=ssl.create_default_context())
        data = bytearray()
        self.close_connection = True
        try:
            c.request("POST", self.path.removeprefix("/anthropic"), raw, h)
            r = c.getresponse()
            meta["status"] = r.status
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() in (
                    "content-type",
                    "retry-after",
                    "request-id",
                    "x-request-id",
                    "cache-control",
                ):
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            while part := r.read1(65536):
                if len(data) < 8 * 1024**2:
                    data.extend(part)
                self.wfile.write(part)
        except Exception as e:
            meta["failure"] = type(e).__name__
            if not meta["status"]:
                try:
                    self.send_error(502)
                except OSError:
                    pass
        finally:
            c.close()
            meta.update(result_fields(bytes(data)))
            meta["seconds"] = round(time.time() - meta["time"], 3)
            with self.server.mutex, self.server.audit.open("a") as f:
                f.write(json.dumps(meta) + "\n")


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, *a):
        pass

    def __init__(self, ip, token, secret, model, task, out):
        super().__init__((ip, 18765), Handler)
        self.token = token
        self.credential = secret
        self.model = model
        self.instruction = task
        self.audit = out / "requests.jsonl"
        self.mutex = threading.Lock()
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def close(self):
        self.shutdown()
        self.server_close()
