"""ينزّل بيانات AI4I 2020 من UCI ويفك ضغطها في data/.

    python data/download.py
"""

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
HERE = Path(__file__).parent


def main():
    target = HERE / "ai4i2020.csv"
    if target.exists():
        print(f"already there: {target}")
        return
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        blob = resp.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
        target.write_bytes(zf.read(name))
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
