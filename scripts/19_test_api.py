"""19  Start the LPVIS API on a free local port, call every endpoint with real data, and write a report.

Output: Results/reports/api_test.md   (pass/fail per check, response times, example responses)
Run:    python scripts/19_test_api.py
"""
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import uvicorn  # noqa: E402

from lpvis.config import load_config  # noqa: E402

cfg = load_config()
O = cfg["paths"]["outputs"]

with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    PORT = s.getsockname()[1]
BASE = f"http://127.0.0.1:{PORT}"

t0 = time.time()
from api.app.main import app  # noqa: E402  (loads the data once)
load_s = time.time() - t0
server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
threading.Thread(target=server.run, daemon=True).start()
for _ in range(100):
    if server.started:
        break
    time.sleep(0.1)


def get(path):
    t = time.time()
    try:
        with urllib.request.urlopen(BASE + path, timeout=30) as r:
            body = r.read()
            ctype = r.headers.get("content-type", "")
            data = json.loads(body) if "json" in ctype else body[:200].decode("utf-8", "replace")
            return r.status, data, (time.time() - t) * 1000
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}"), (time.time() - t) * 1000


checks = []


def check(name, path, test):
    status, data, ms = get(path)
    try:
        ok = bool(test(status, data))
    except Exception as e:  # noqa: BLE001
        ok, data = False, {"test_error": str(e), "response": data}
    checks.append((name, path, ok, status, ms, data))


import pandas as pd  # noqa: E402

_final = pd.read_csv(sorted(Path(cfg["paths"]["processed"]).glob("lpvis_final_cells_*.csv"))[-1])
EMPTY = _final[~_final.inhabited.astype(bool)].cell_id.iloc[0]        # an uninhabited cell: must not be ranked
N_PRI = int(_final.priority.astype(bool).sum())

check("health", "/health", lambda s, d: s == 200 and d["status"] == "ok" and d["latest_year"] >= 2024)
check("model info", "/model", lambda s, d: s == 200 and d["cv_spearman"] > 0.5 and d["priority_cells"] == N_PRI
      and 0 < d["confident_priority_cells"] <= d["priority_cells"] and d["inhabited_cells"] < d["cells"])
check("one cell, latest year", "/cells/C841_6905",
      lambda s, d: s == 200 and d["wealth_lo"] <= d["wealth_native"] <= d["wealth_hi"] and "priority" in d
      and "p_priority" in d)
check("one cell, 2019", "/cells/C841_6905?year=2019", lambda s, d: s == 200 and d["year"] == 2019)
check("uninhabited cell is not ranked", f"/cells/{EMPTY}",
      lambda s, d: s == 200 and d["inhabited"] is False and d["wealth_quintile"] is None and d["priority"] is False)
check("unknown cell -> 404", "/cells/C1_1", lambda s, d: s == 404)
check("locate a point (Gulberg)", "/locate?lon=74.3436&lat=31.5204",
      lambda s, d: s == 200 and d["cell_id"].startswith("C") and d["wealth_quintile"] in (1, 2, 3, 4, 5))
check("point outside grid -> 404", "/locate?lon=74.75&lat=31.75", lambda s, d: s == 404)
check("point outside bounds -> 422", "/locate?lon=10&lat=10", lambda s, d: s == 422)
check("mouza summary (Lakhu Dar)", "/mouzas/17379", lambda s, d: s == 200 and d["mouza_name"] == "Lakhu Dar"
      and d["expected_priority_cells"] > 0)
check("tehsils", "/tehsils", lambda s, d: s == 200 and len(d) == 10
      and all(d[i]["wealth_mean"] <= d[i + 1]["wealth_mean"] for i in range(len(d) - 1)))
check("priority list, most certain first", "/priority?limit=20",
      lambda s, d: s == 200 and len(d) == 20 and all(d[i]["p_priority"] >= d[i + 1]["p_priority"] for i in range(19)))
check("limit too large -> 422", "/priority?limit=5000", lambda s, d: s == 422)
check("web map at /", "/", lambda s, d: s == 200 and "LPVIS" in str(d))
check("Swagger docs", "/docs", lambda s, d: s == 200)

server.should_exit = True
n_ok = sum(c[2] for c in checks)
lines = ["# LPVIS API test", "", f"{app.title} {app.version} · data loaded in {load_s:.1f} s · "
         f"{n_ok}/{len(checks)} checks passed", "", "| check | request | result | HTTP | ms |", "|---|---|---|---|---|"]
lines += [f"| {n} | `{p}` | {'PASS' if ok else 'FAIL'} | {st} | {ms:.0f} |" for n, p, ok, st, ms, _ in checks]
lines += ["", "## Example responses", ""]
for n, p, ok, st, ms, d in checks:
    if n in ("one cell, latest year", "locate a point (Gulberg)", "model info") or not ok:
        lines += [f"**{n}** `{p}`", "", "```json", json.dumps(d, indent=2)[:2500], "```", ""]
(O / "reports").mkdir(exist_ok=True)
(O / "reports" / "api_test.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines[:4 + len(checks) + 2]))
sys.exit(0 if n_ok == len(checks) else 1)
