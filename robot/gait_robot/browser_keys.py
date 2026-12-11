"""Keyboard teleop from the viewer's browser tab: keys go from the laptop's browser to the
robot rather than through a terminal (which repeats only the newest key held, so w + a could
not both be held there).

How it works:
- Browser: a script injected into the viewer page listens for keys and sends them to
  KeyServer over HTTP, on the viewer's port + 1 (on the robot: open http://<jetson>:8091,
  and 8092 must be reachable too). Held keys go out on every change and every HEARTBEAT s;
  one-shot presses (q / e / space, i / m / o) at once. While teleop is on it takes the keys
  before viser's own WASD / QE camera keys.
- On / off: add_teleop's checkbox, in gait-robot's viewer and in gait-robot-sim's window
  (both send to gait-robot's KeyServer). Off, a page sends nothing and the keys move the
  camera again.
- Robot: KeyServer keeps each tab's held keys; a tab not heard from for KEY_TIMEOUT s holds
  nothing (closed tab, lost Wi-Fi, laptop asleep: the robot stops).

Connected to:
    used by  viewer.py (KeyServer and the checkbox), sim.py (the checkbox, sending to
             gait-robot's KeyServer)
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

KEY_PORT = 8092  # gait-robot's: its viewer's port (8091) + 1
HEARTBEAT = 0.1  # s between the page's held-key updates
KEY_TIMEOUT = 0.5  # s without one: that tab holds nothing
HELD_KEYS = ("w", "s", "a", "d", "left", "right")  # count while down
PRESS_KEYS = ("q", "e", "up", "down", "space", "i", "m", "o")  # once per press
# KeyboardEvent.code -> our key names (the terminal's: robot.Keyboard)
CODES = {"KeyW": "w", "KeyS": "s", "KeyA": "a", "KeyD": "d", "KeyQ": "q", "KeyE": "e",
         "ArrowUp": "up", "ArrowDown": "down", "ArrowLeft": "left", "ArrowRight": "right",
         "Space": "space", "KeyI": "i", "KeyM": "m", "KeyO": "o"}


class KeyServer:
    """The robot's end: HTTP GET /keys?id=..&held=w,a&press=e -> {"ok": true}."""

    def __init__(self, port: int, host: str = "0.0.0.0"):  # noqa: S104 -- the laptop's browser
        self.port = port
        self._lock = threading.Lock()
        self._held: dict[str, tuple[float, set[str]]] = {}  # tab id -> (last seen, held)
        self._presses: list[str] = []
        ks = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 -- http.server's name
                url = urlparse(self.path)
                if url.path != "/keys":
                    self.send_error(404)
                    return
                q = parse_qs(url.query)
                ks.receive(q.get("id", [""])[0], _keys(q, "held", HELD_KEYS),
                           _keys(q, "press", PRESS_KEYS))
                body = b'{"ok": true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")  # the viewer's port
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):  # 10 requests a second: not on the terminal
                pass

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def receive(self, tab: str, held: list[str], presses: list[str],
                now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            self._held[tab] = (now, set(held))
            self._presses += presses

    def take(self, now: float | None = None) -> tuple[list[str], set[str]]:
        """(presses since the last call, keys held now in any live tab)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            presses, self._presses = self._presses, []
            held: set[str] = set()
            for tab, (t, keys) in list(self._held.items()):
                if now - t > KEY_TIMEOUT:
                    del self._held[tab]
                else:
                    held |= keys
            return presses, held

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _keys(q: dict, name: str, allowed: tuple[str, ...]) -> list[str]:
    return [k for k in ",".join(q.get(name, [])).split(",") if k in allowed]


def page_script(port: int) -> str:
    """The browser's end, run once per page (viser replays it to every new tab). A small
    badge, bottom left, says whether the keys reach the robot."""
    return f"""
(() => {{
  if (window.__gaitKeys) return;
  window.__gaitKeys = true;
  const url = location.protocol + "//" + location.hostname + ":{port}/keys";
  const id = Math.random().toString(36).slice(2);
  const CODES = {json.dumps(CODES)};
  const HELD = new Set({json.dumps(list(HELD_KEYS))});
  const held = new Set();
  let presses = [], on = false, ok = false;
  const badge = document.createElement("div");
  badge.style.cssText = "position:fixed;left:12px;bottom:12px;z-index:10000;padding:6px 10px;"
    + "border-radius:6px;font:600 13px system-ui,sans-serif;color:#fff;pointer-events:none;"
    + "display:none";
  document.body.appendChild(badge);
  const show = () => {{
    badge.style.display = on || !ok ? "block" : "none";
    badge.style.background = !ok ? "#d32f2f" : "#2e9e44";
    badge.textContent = !ok ? "keys: robot unreachable (port {port})"
      : "keys -> robot" + (held.size ? ": " + [...held].join(" + ") : "");
  }};
  const send = () => {{
    const q = "?id=" + id + "&held=" + [...held].join(",") + "&press=" + presses.join(",");
    presses = [];
    fetch(url + q, {{cache: "no-store"}}).then(r => r.json())
      .then(() => {{ ok = true; show(); }})
      .catch(() => {{ ok = false; show(); }});
  }};
  window.__gaitKeysSet = v => {{  // the window's checkbox (toggle_script)
    if (on && !v) {{ held.clear(); send(); }}  // let go of everything once
    on = !!v; ok = ok || !on; show();
  }};
  const typing = e => /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)
    || e.target.isContentEditable;
  window.addEventListener("keydown", e => {{
    const k = CODES[e.code];
    if (!on || !k || typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    e.preventDefault(); e.stopImmediatePropagation();  // not to viser's camera keys
    if (HELD.has(k)) {{ if (!held.has(k)) {{ held.add(k); send(); }} }}
    else if (!e.repeat || k === "q" || k === "e" || k === "up" || k === "down") {{
      presses.push(k); send();
    }}
    show();
  }}, true);
  window.addEventListener("keyup", e => {{
    const k = CODES[e.code];
    if (!on || !k) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (held.delete(k)) send();
    show();
  }}, true);
  const letGo = () => {{ if (!on) return; held.clear(); send(); show(); }};
  window.addEventListener("blur", letGo);
  document.addEventListener("visibilitychange", letGo);
  setInterval(() => {{ if (on) send(); }}, {round(HEARTBEAT * 1000)});
}})();
"""


def toggle_script(on: bool) -> str:
    return f"window.__gaitKeysSet && window.__gaitKeysSet({'true' if on else 'false'});"


def add_teleop(server, port: int, label: str = "Keyboard teleop in the browser"):
    """The page script (into every page of this viser server, new ones too) and its
    checkbox, in the current GUI folder. Keys go to a KeyServer on `port`, same host."""
    from viser import _messages  # viser's own way to run a script in a page

    run = lambda src: server.gui._websock_interface.queue_message(
        _messages.RunJavascriptMessage(source=src))
    run(page_script(port))
    box = server.gui.add_checkbox(label, initial_value=False,
                                  hint="w walk / s walk back (held) · q / e set speed · "
                                       "a / d turn · "
                                       "space set speed 0 · i / m / o modes")
    box.on_update(lambda e: run(toggle_script(e.target.value)))
    return box
