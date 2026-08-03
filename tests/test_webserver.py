# Functional tests for the phone-facing web server (translator/webserver.py):
# pages, fresh-join (no backlog), /history, Last-Event-ID resume, live push,
# and operator clear. Uses a real server on port 8899.
#
#   .\.venv\Scripts\python.exe tests\test_webserver.py
import http.client
import json
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from translator.webserver import TranscriptServer  # noqa: E402

PORT = 8899
srv = TranscriptServer(PORT)
srv.start()

# Events broadcast BEFORE any viewer connects
srv.broadcast("input", "Hola a todos.")
srv.broadcast("translation", "Hello everyone.")


def sse_connect(headers=None):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=10)
    c.request("GET", "/events", headers=headers or {})
    r = c.getresponse()
    assert r.status == 200
    return c, r


def read_events(r, n, out):
    while len(out) < n:
        line = r.fp.readline().decode().strip()
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))


# 1) pages serve
for path in ("/", "/input", "/translation"):
    c = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
    c.request("GET", path)
    assert c.getresponse().status == 200
    c.close()
print("1) pages OK")

# 2) fresh viewer gets NO backlog — only events after connect
c, r = sse_connect()
got = []
threading.Timer(0.3, lambda: srv.broadcast("translation", "Live only.")).start()
read_events(r, 1, got)
assert got == [{"kind": "translation", "text": "Live only."}], got
print("2) fresh join starts from now OK")

# 3) /history returns the whole session including pre-join events
h = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
h.request("GET", "/history")
hist = json.loads(h.getresponse().read())["events"]
assert [e["text"] for e in hist] == ["Hola a todos.", "Hello everyone.", "Live only."]
assert all("id" in e for e in hist)
h.close()
print("3) /history OK:", len(hist), "events with ids")

# 4) reconnect with Last-Event-ID replays exactly the missed events
srv.broadcast("input", "Missed while offline.")
c2, r2 = sse_connect(headers={"Last-Event-ID": str(hist[-1]["id"])})
got2 = []
read_events(r2, 1, got2)
assert got2 == [{"kind": "input", "text": "Missed while offline."}], got2
c2.close()
print("4) Last-Event-ID resume OK")

# 5) operator clear: history empties and connected viewers get a clear event
srv.clear()
read_events(r, 3, got)  # original viewer: missed-input event, then clear
assert got[-1] == {"kind": "clear", "text": ""}, got
h = http.client.HTTPConnection("127.0.0.1", PORT, timeout=5)
h.request("GET", "/history")
assert json.loads(h.getresponse().read())["events"] == []
h.close()
c.close()
print("5) clear OK: history empty, clear event delivered to viewers")

srv.stop()
print("ALL WEB SERVER TESTS PASSED")
