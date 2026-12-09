"""Machine data for the line: the AI4I 2020 Predictive Maintenance dataset, mapped onto stations.

AI4I 2020 (S. Matzka, UCI ML Repository, CC BY 4.0) has 10,000 records with air and process
temperature, rotational speed, torque, tool wear and five failure modes:
  TWF tool wear failure, HDF heat dissipation failure, PWF power failure,
  OSF overstrain failure, RNF random failure.

  python data/sensor_data.py --download   # fetch the real CSV from UCI into data/ai4i2020.csv
  python data/sensor_data.py              # build data/sensor_readings.csv

If data/ai4i2020.csv is missing (e.g. in CI or an offline environment), records are generated with
the failure rules documented for AI4I 2020, so every tool and test still runs. The output says which
source was used.

Mapping onto the line: records are spread evenly over 2025-01-01 .. 2026-08-31 and assigned to
stations ST10..ST60 in turn, so sensor data and maintenance tickets describe the same machines and
period. This mapping is our own; AI4I itself has no stations or timestamps.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import random
import urllib.request
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
RAW = ROOT / "ai4i2020.csv"
OUT = ROOT / "sensor_readings.csv"
UCI_ZIP = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
STATIONS = ["ST10", "ST20", "ST30", "ST40", "ST50", "ST60"]
START, END = datetime(2025, 1, 1), datetime(2026, 8, 31)
OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}
# AI4I failure mode -> cause in the maintenance ontology
FAILURE_CAUSE = {"TWF": "wear", "HDF": "cooling", "PWF": "power_failure", "OSF": "overstrain", "RNF": None}
FIELDS = ["udi", "ts", "station", "product_type", "air_temp_k", "process_temp_k", "rpm", "torque_nm",
          "tool_wear_min", "machine_failure", "twf", "hdf", "pwf", "osf", "rnf", "source"]


def download() -> Path:
    with urllib.request.urlopen(UCI_ZIP, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    name = next(n for n in z.namelist() if n.endswith(".csv"))
    RAW.write_bytes(z.read(name))
    return RAW


def _read_real() -> list[dict]:
    rows = []
    with open(RAW, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            rows.append({"udi": int(r["UDI"]), "product_type": r["Type"],
                         "air_temp_k": float(r["Air temperature [K]"]), "process_temp_k": float(r["Process temperature [K]"]),
                         "rpm": int(r["Rotational speed [rpm]"]), "torque_nm": float(r["Torque [Nm]"]),
                         "tool_wear_min": int(r["Tool wear [min]"]), "machine_failure": int(r["Machine failure"]),
                         "twf": int(r["TWF"]), "hdf": int(r["HDF"]), "pwf": int(r["PWF"]), "osf": int(r["OSF"]),
                         "rnf": int(r["RNF"]), "source": "AI4I 2020 (UCI)"})
    return rows


def _generate(n: int = 10000, seed: int = 2020) -> list[dict]:
    """Records following the documented AI4I 2020 generation and failure rules."""
    rnd = random.Random(seed)
    air, proc_walk = 300.0, 0.0
    wear, wear_limit = 0, rnd.uniform(200, 240)
    rows = []
    for i in range(1, n + 1):
        air = 300.0 + 0.985 * (air - 300.0) + rnd.gauss(0, 0.35)        # random walk, sd ~2 K around 300 K
        proc_walk = 0.98 * proc_walk + rnd.gauss(0, 0.2)                  # random walk, sd ~1 K
        process = air + 10.0 + proc_walk
        ptype = rnd.choices("LMH", weights=[50, 30, 20])[0]
        torque = min(76.6, max(3.8, rnd.gauss(40, 10)))
        rpm = int(min(2886, max(1168, 1538 - 15.8 * (torque - 40) + rnd.gauss(0, 85))))
        wear += {"H": 5, "M": 3, "L": 2}[ptype]
        power = torque * rpm * 2 * math.pi / 60
        twf = 0
        if wear >= wear_limit:                                            # tool replaced or fails at 200-240 min
            twf = 1 if rnd.random() < 0.42 else 0
            if not twf:
                wear, wear_limit = 0, rnd.uniform(200, 240)
        hdf = int(process - air < 8.6 and rpm < 1380)
        pwf = int(power < 3500 or power > 9000)
        osf = int(wear * torque > OSF_LIMIT[ptype])
        rnf = int(rnd.random() < 0.001)
        failure = int(any((twf, hdf, pwf, osf, rnf)))
        rows.append({"udi": i, "product_type": ptype, "air_temp_k": round(air, 1), "process_temp_k": round(process, 1),
                     "rpm": rpm, "torque_nm": round(torque, 1), "tool_wear_min": wear, "machine_failure": failure,
                     "twf": twf, "hdf": hdf, "pwf": pwf, "osf": osf, "rnf": rnf,
                     "source": "generated with AI4I 2020 rules"})
        if twf or osf:  # a failed or overstrained tool is replaced
            wear, wear_limit = 0, rnd.uniform(200, 240)
    return rows


def build() -> tuple[Path, str]:
    rows = _read_real() if RAW.exists() else _generate()
    step = (END - START) / len(rows)
    for i, r in enumerate(rows):
        r["ts"] = (START + step * i).strftime("%Y-%m-%d %H:%M")
        r["station"] = STATIONS[i % len(STATIONS)]
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return OUT, rows[0]["source"]


def ensure() -> Path:
    if not OUT.exists():
        build()
    return OUT


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    if a.download:
        print("downloaded", download())
    path, source = build()
    print(f"wrote {path.name} from: {source}")
