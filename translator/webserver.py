"""Phone-facing live transcript web server (stdlib only, no dependencies).

Serves three mobile-friendly pages on the local network:
    /             both the input transcript and the English translation
    /input        input-language transcript only
    /translation  English translation only

Text is pushed to browsers over Server-Sent Events (/events). New viewers
start from the moment they load the page; a "Show earlier" button fetches
/history (the in-memory session backlog) on demand. Every event carries an
id, so EventSource's automatic reconnect (which echoes Last-Event-ID)
resumes exactly where the phone dropped off — no gaps, no duplicates.

Storage: everything lives in this process's memory (last MAX_HISTORY events),
nothing is written to disk, and it is gone when the app closes. The desktop
Clear button empties the buffer and wipes connected phones' screens.
"""

import json
import queue
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_HISTORY = 1000       # keep the last N text events for late joiners
KEEPALIVE_SECONDS = 15   # SSE comment ping so proxies don't drop the stream

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live Translation</title>
<style>
  * { box-sizing: border-box; }
  body { background:#111; color:#f2f2f2; margin:0; padding:0 0 4rem 0;
         font-family: system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif; }
  header { position:sticky; top:0; background:#1b1b1b; padding:.7rem 1rem;
           border-bottom:1px solid #333; display:flex; gap:1rem;
           justify-content:space-between; align-items:center; }
  h1 { font-size:1rem; margin:0; color:#8ab4f8; white-space:nowrap; }
  nav a { color:#9a9a9a; text-decoration:none; margin-left:.8rem; font-size:.9rem; }
  nav a.active { color:#fff; font-weight:600; }
  #earlier { display:block; margin:1rem auto 0; padding:.45rem 1.1rem;
             background:#26313f; color:#8ab4f8; border:1px solid #3a4a5f;
             border-radius:999px; font-size:.85rem; cursor:pointer; }
  #feed { padding:1rem; font-size:1.35rem; line-height:1.9; }
  .in { color:#ffd97d; }
  .tr { color:#8ef0b6; }
  .lbl { font-size:.7rem; opacity:.55; margin-right:.4rem; text-transform:uppercase; }
  #status { position:fixed; bottom:0; left:0; right:0; background:#1b1b1b;
            color:#777; font-size:.75rem; padding:.4rem 1rem;
            border-top:1px solid #333; }
</style>
</head>
<body data-feed="__FEED__">
<header>
  <h1>Live Translation</h1>
  <nav>
    <a href="/" class="__ACTIVE_BOTH__">Both</a>
    <a href="/input" class="__ACTIVE_IN__">Input</a>
    <a href="/translation" class="__ACTIVE_TR__">English</a>
  </nav>
</header>
<button id="earlier">Show earlier text</button>
<div id="feed"></div>
<div id="status">connecting…</div>
<script>
  const FEED = document.body.dataset.feed;
  const feedEl = document.getElementById('feed');
  const statusEl = document.getElementById('status');
  const earlierBtn = document.getElementById('earlier');

  // Stick to the bottom unless the user scrolled up to read history
  let stick = true;
  window.addEventListener('scroll', () => {
    stick = (window.innerHeight + window.scrollY) >= document.body.scrollHeight - 80;
  });

  const wanted = (m) => (m.kind === 'input' || m.kind === 'translation') &&
                        (FEED === 'both' || m.kind === FEED);

  function makeNode(m) {
    const span = document.createElement('span');
    span.className = m.kind === 'input' ? 'in' : 'tr';
    if (FEED === 'both') {
      const lbl = document.createElement('span');
      lbl.className = 'lbl';
      lbl.textContent = m.kind === 'input' ? '\\u25B6' : '=';
      span.appendChild(lbl);
    }
    span.appendChild(document.createTextNode(m.text + ' '));
    if (FEED === 'both') {           // one line per event, interleaved
      const line = document.createElement('div');
      line.appendChild(span);
      return line;
    }
    return span;                      // continuous flowing text
  }

  // Id of the first event received live — history older than this can be
  // pulled in with the "Show earlier" button without duplicating anything.
  let firstLiveId = Infinity;

  earlierBtn.addEventListener('click', async () => {
    earlierBtn.disabled = true;
    try {
      const r = await fetch('/history');
      const events = (await r.json()).events
        .filter(m => m.id < firstLiveId && wanted(m));
      const wrap = document.createElement('div');
      for (const m of events) wrap.appendChild(makeNode(m));
      feedEl.insertBefore(wrap, feedEl.firstChild);
      earlierBtn.remove();
    } catch (err) {
      earlierBtn.disabled = false;
    }
  });

  const es = new EventSource('/events');
  es.onopen = () => statusEl.textContent = 'live';
  es.onerror = () => statusEl.textContent = 'reconnecting…';
  es.onmessage = (e) => {
    const m = JSON.parse(e.data);
    if (m.kind === 'clear') {         // operator cleared the session
      feedEl.innerHTML = '';
      return;
    }
    if (!wanted(m)) return;
    if (e.lastEventId) {
      firstLiveId = Math.min(firstLiveId, parseInt(e.lastEventId, 10));
    }
    feedEl.appendChild(makeNode(m));
    if (stick) window.scrollTo(0, document.body.scrollHeight);
  };

  // Keep the phone screen awake while following, where supported
  if ('wakeLock' in navigator) {
    const req = () => navigator.wakeLock.request('screen').catch(() => {});
    req();
    document.addEventListener('visibilitychange', () => {
      if (!document.hidden) req();
    });
  }
</script>
</body>
</html>
"""

ROUTES = {"/": "both", "/input": "input", "/translation": "translation"}


def render_page(feed):
    html = PAGE_TEMPLATE.replace("__FEED__", feed)
    for token, name in (("__ACTIVE_BOTH__", "both"),
                        ("__ACTIVE_IN__", "input"),
                        ("__ACTIVE_TR__", "translation")):
        html = html.replace(token, "active" if feed == name else "")
    return html.encode("utf-8")


def lan_ip():
    """This machine's LAN address — what phones on the same Wi-Fi should open."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))  # no packet is actually sent (UDP connect)
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


class TranscriptServer:
    """Threaded HTTP server broadcasting transcript events to all viewers."""

    def __init__(self, port):
        self.port = port
        self._events = []           # ordered [(id, kind, text)] session history
        self._next_id = 0
        self._clients = set()       # queue.Queue per connected SSE viewer
        self._lock = threading.Lock()
        self._httpd = None
        self._thread = None

    # ---- publishing (called from the inference worker thread) ----
    def broadcast(self, kind, text):
        with self._lock:
            eid = self._next_id
            self._next_id += 1
            self._events.append((eid, kind, text))
            if len(self._events) > MAX_HISTORY:
                self._events = self._events[-MAX_HISTORY:]
            clients = list(self._clients)
        for q in clients:
            q.put((eid, kind, text))

    def clear(self):
        """Empty the in-memory history and wipe all connected viewers' screens.
        Called from the desktop Clear button (operator-only)."""
        with self._lock:
            self._events = []       # ids keep incrementing (reconnect safety)
            clients = list(self._clients)
        for q in clients:
            q.put((None, "clear", ""))

    # ---- SSE client registry ----
    def _register(self, last_event_id):
        """last_event_id: from the Last-Event-ID header on EventSource
        reconnects. Fresh viewers (-1) start from now; reconnecting viewers
        get exactly the events they missed."""
        q = queue.Queue()
        with self._lock:
            missed = [e for e in self._events if e[0] > last_event_id] \
                if last_event_id >= 0 else []
            self._clients.add(q)
        return q, missed

    def _unregister(self, q):
        with self._lock:
            self._clients.discard(q)

    def history_snapshot(self):
        with self._lock:
            return list(self._events)

    # ---- lifecycle ----
    def start(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):  # keep the console quiet
                pass

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path in ROUTES:
                    body = render_page(ROUTES[path])
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif path == "/events":
                    self._serve_events()
                elif path == "/history":
                    events = [{"id": i, "kind": k, "text": t}
                              for i, k, t in server.history_snapshot()]
                    body = json.dumps({"events": events}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()

            def _serve_events(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                # EventSource sends Last-Event-ID when it auto-reconnects;
                # fresh page loads don't, and start from "now".
                try:
                    last_id = int(self.headers.get("Last-Event-ID", "-1"))
                except ValueError:
                    last_id = -1

                q, missed = server._register(last_id)
                try:
                    for eid, kind, text in missed:
                        self._send_event(eid, kind, text)
                    while True:
                        try:
                            eid, kind, text = q.get(timeout=KEEPALIVE_SECONDS)
                            self._send_event(eid, kind, text)
                        except queue.Empty:
                            # comment line = keepalive, ignored by EventSource
                            self.wfile.write(b": ping\n\n")
                            self.wfile.flush()
                except (ConnectionError, OSError):
                    pass  # viewer left / phone slept — normal
                finally:
                    server._unregister(q)

            def _send_event(self, eid, kind, text):
                payload = json.dumps({"kind": kind, "text": text})
                msg = f"data: {payload}\n\n" if eid is None \
                    else f"id: {eid}\ndata: {payload}\n\n"
                self.wfile.write(msg.encode("utf-8"))
                self.wfile.flush()

        class QuietServer(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                pass  # phones disconnecting mid-request is routine, not an error

        self._httpd = QuietServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
