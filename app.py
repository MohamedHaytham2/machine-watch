"""لوحة مراقبة حالة الماكينة: خادم صغير بدون أي إطار عمل.

    python train.py     # ينتج model.joblib و held_out_sample.csv
    python app.py       # يفتح http://127.0.0.1:8000

كل المسارات ترجع JSON ما عدا الصفحة نفسها.
"""

import json
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
WEB = ROOT
BUNDLE = joblib.load(ROOT / "model.joblib")
MODEL = BUNDLE["model"]
FEATURES = BUNDLE["features"]
HELD = pd.read_csv(ROOT / "held_out_sample.csv")
RESULTS = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))

# حدود كل مدخل، مأخوذة من نطاق البيانات نفسها
RANGES = {
    "air_temp": (295.0, 305.0, 300.0),
    "process_temp": (305.0, 315.0, 310.0),
    "rpm": (1168.0, 2886.0, 1500.0),
    "torque": (3.8, 76.6, 40.0),
    "tool_wear": (0.0, 253.0, 60.0),
}


def row_to_features(raw):
    """يحوّل قراءات الحساسات إلى صف الموديل، بنفس الاشتقاقات اللي في train.py."""
    air = float(raw.get("air_temp", RANGES["air_temp"][2]))
    proc = float(raw.get("process_temp", RANGES["process_temp"][2]))
    rpm = float(raw.get("rpm", RANGES["rpm"][2]))
    torque = float(raw.get("torque", RANGES["torque"][2]))
    wear = float(raw.get("tool_wear", RANGES["tool_wear"][2]))
    kind = str(raw.get("type", "M")).upper()[:1] or "M"
    return {
        "air_temp": air,
        "process_temp": proc,
        "rpm": rpm,
        "torque": torque,
        "tool_wear": wear,
        "temp_diff": proc - air,
        "power": torque * rpm * 2 * np.pi / 60.0,
        "strain": wear * torque,
        "type_L": int(kind == "L"),
        "type_M": int(kind == "M"),
        "type_H": int(kind == "H"),
    }


def predict(raw):
    feats = row_to_features(raw)
    X = pd.DataFrame([[feats[f] for f in FEATURES]], columns=FEATURES)
    proba = float(MODEL.predict_proba(X)[0, 1])
    if proba >= 0.5:
        level = "danger"
        ar, en = "خطر: الماكينة على وشك التعطل", "At risk: the machine is about to fail"
    elif proba >= 0.15:
        level = "warn"
        ar, en = "تحذير: راقب الماكينة عن قرب", "Warning: watch the machine closely"
    else:
        level = "ok"
        ar, en = "سليمة: القراءات في المدى الآمن", "Healthy: readings in the safe range"
    return {"proba": round(proba, 4), "level": level, "label_ar": ar, "label_en": en, "features": feats}


class Handler(SimpleHTTPRequestHandler):
    server_version = "machine-watch/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def log_message(self, fmt, *args):  # يبقى الكونسول هادي أثناء العرض
        pass

    def _json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/api/meta":
            return self._json({
                "results": RESULTS,
                "ranges": {k: {"min": v[0], "max": v[1], "default": v[2]} for k, v in RANGES.items()},
                "rows": int(len(HELD)),
            })
        if path == "/api/rows":
            top = HELD.sort_values("proba", ascending=False).head(14)
            return self._json({"rows": [
                {**{f: round(float(r[f]), 2) for f in ("rpm", "torque", "tool_wear", "temp_diff", "power", "strain")},
                 "proba": round(float(r["proba"]), 3),
                 "failure": int(r["failure"])}
                for _, r in top.iterrows()
            ]})
        if path == "/api/sample":
            pick = HELD.sample(1, random_state=int(np.random.randint(0, 10**6))).iloc[0]
            return self._json({k: round(float(pick[k]), 1) for k in RANGES})
        return super().do_GET()

    def do_POST(self):
        if self.path.split("?")[0] != "/api/predict":
            return self._json({"error": "not found"}, 404)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            raw = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            return self._json({"error": "bad json"}, 400)
        return self._json(predict(raw))


def main():
    port = 8000
    print(f"dashboard on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
