"""Machine-data tools on DuckDB: read-only SQL, station summaries and failure indicators."""
from __future__ import annotations

import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "data"))

from sensor_data import FAILURE_CAUSE, OSF_LIMIT, ensure  # noqa: E402

SCHEMA = """Table sensor_readings (one row per process cycle, AI4I 2020 mapped onto stations):
  udi INTEGER, ts TIMESTAMP, station VARCHAR ('ST10'..'ST60'), product_type VARCHAR ('L','M','H'),
  air_temp_k DOUBLE, process_temp_k DOUBLE, rpm INTEGER, torque_nm DOUBLE, tool_wear_min INTEGER,
  machine_failure INTEGER (0/1), twf, hdf, pwf, osf, rnf INTEGER (0/1 per failure mode:
  tool wear, heat dissipation, power, overstrain, random)
Stations: ST10 press-fit, ST20 screwdriving, ST30 laser welding, ST40 leak test, ST50 vision, ST60 robot.
Data spans 2025-01-01 to 2026-08-31."""

FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|pragma|install|load|export|"
                       r"import|call|set|reset|checkpoint|vacuum|grant|truncate|replace|read_csv\w*|read_parquet|"
                       r"read_json\w*|read_text|read_blob|glob)\b", re.I)


class SqlGuardError(ValueError):
    pass


def check_sql(sql: str) -> str:
    """Allow a single read-only SELECT/WITH statement; refuse anything that writes or reads files."""
    s = re.sub(r"--[^\n]*|/\*.*?\*/", " ", sql, flags=re.S).strip().rstrip(";").strip()
    if ";" in s:
        raise SqlGuardError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise SqlGuardError("Only SELECT queries are allowed.")
    m = FORBIDDEN.search(s)
    if m:
        raise SqlGuardError(f"Keyword or function not allowed: {m.group(0)}")
    return s


class SensorDB:
    def __init__(self, csv_path: Path | None = None, max_rows: int = 200):
        path = csv_path or ensure()
        self.con = duckdb.connect(":memory:")
        self.con.execute(f"CREATE TABLE sensor_readings AS SELECT * FROM read_csv_auto('{Path(path).as_posix()}', "
                         f"types={{'ts': 'TIMESTAMP'}})")
        self.source = self.con.execute("SELECT any_value(source) FROM sensor_readings").fetchone()[0]
        # Defence in depth: no file or network access, and the setting cannot be changed back.
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")
        self.max_rows = max_rows

    def run_sql(self, sql: str) -> dict:
        q = check_sql(sql)
        cur = self.con.execute(f"SELECT * FROM ({q}) AS q LIMIT {self.max_rows + 1}")
        cols = [d[0] for d in cur.description]
        rows = cur.fetchall()
        return {"columns": cols, "rows": [[_plain(v) for v in r] for r in rows[: self.max_rows]],
                "truncated": len(rows) > self.max_rows}

    def failures(self, station: str | None = None, start: str | None = None, end: str | None = None, limit: int = 20) -> list[dict]:
        where, args = ["machine_failure = 1"], []
        if station:
            where.append("station = ?"); args.append(station)
        if start:
            where.append("ts >= ?"); args.append(start)
        if end:
            where.append("ts <= ?"); args.append(end)
        cur = self.con.execute(f"SELECT ts, station, product_type, twf, hdf, pwf, osf, rnf FROM sensor_readings "
                               f"WHERE {' AND '.join(where)} ORDER BY ts LIMIT {int(limit)}", args)
        out = []
        for ts, st, pt, *flags in cur.fetchall():
            modes = [m for m, f in zip(("TWF", "HDF", "PWF", "OSF", "RNF"), flags) if f]
            out.append({"ts": str(ts)[:16], "station": st, "product_type": pt, "modes": modes})
        return out

    def summary(self, station: str, start: str, end: str) -> dict:
        r = self.con.execute("""SELECT count(*), round(avg(air_temp_k),1), round(avg(process_temp_k - air_temp_k),2),
            round(avg(rpm)), round(avg(torque_nm),1), max(tool_wear_min), sum(machine_failure)
            FROM sensor_readings WHERE station = ? AND ts BETWEEN ? AND ?""", [station, start, end]).fetchone()
        keys = ["records", "avg_air_temp_k", "avg_temp_diff_k", "avg_rpm", "avg_torque_nm", "max_tool_wear_min", "failures"]
        return {"station": station, "from": start, "to": end, **{k: _plain(v) for k, v in zip(keys, r)}}

    def indicators(self, station: str, date: str, hours: int = 24) -> dict:
        """Evaluate the AI4I failure rules on the records around a date and name the most likely cause."""
        t = datetime.fromisoformat(date[:16] if len(date) > 10 else date + " 12:00")
        lo, hi = (t - timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M"), (t + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M")
        rows = self.con.execute("""SELECT ts, product_type, air_temp_k, process_temp_k, rpm, torque_nm, tool_wear_min,
            twf, hdf, pwf, osf, rnf FROM sensor_readings WHERE station = ? AND ts BETWEEN ? AND ? ORDER BY ts""",
                                [station, lo, hi]).fetchall()
        if not rows:
            return {"station": station, "window": [lo, hi], "records": 0, "likely_cause": None,
                    "note": "No sensor records for this station and time."}
        counts = {"TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0}
        recorded = {"TWF": 0, "HDF": 0, "PWF": 0, "OSF": 0, "RNF": 0}
        peak = {"tool_wear_min": 0, "min_temp_diff_k": 99.0, "max_wear_x_torque": 0.0, "power_w_range": [1e9, 0.0]}
        for ts, pt, air, proc, rpm, torque, wear, *flags in rows:
            power = torque * rpm * 2 * 3.14159265 / 60
            diff = proc - air
            counts["TWF"] += wear >= 200
            counts["HDF"] += diff < 8.6 and rpm < 1380
            counts["PWF"] += power < 3500 or power > 9000
            counts["OSF"] += wear * torque > OSF_LIMIT[pt]
            for m, f in zip(recorded, flags):
                recorded[m] += f
            peak["tool_wear_min"] = max(peak["tool_wear_min"], wear)
            peak["min_temp_diff_k"] = round(min(peak["min_temp_diff_k"], diff), 2)
            peak["max_wear_x_torque"] = round(max(peak["max_wear_x_torque"], wear * torque))
            peak["power_w_range"] = [round(min(peak["power_w_range"][0], power)), round(max(peak["power_w_range"][1], power))]
        # Recorded failures are the strongest evidence; otherwise rule violations. Prefer specific
        # modes over TWF (tool wear is often high and is also part of OSF).
        # The record closest to the asked time decides first: other failures in the window may be unrelated.
        nearest = min(rows, key=lambda r: abs((r[0] - t).total_seconds()))
        near_modes = [m for m, f in zip(("TWF", "HDF", "PWF", "OSF", "RNF"), nearest[7:]) if f]
        near_modes = sorted(near_modes, key=lambda m: m == "TWF")  # prefer specific modes over tool wear
        ranked = sorted(recorded, key=lambda m: (-recorded[m], m == "TWF"))
        mode = near_modes[0] if near_modes else (ranked[0] if recorded[ranked[0]] else None)
        if mode is None:
            viol = sorted(counts, key=lambda m: (-counts[m], m == "TWF"))
            mode = viol[0] if counts[viol[0]] else None
        return {"station": station, "window": [lo, hi], "records": len(rows), "recorded_failures": recorded,
                "nearest_record": {"ts": nearest[0].strftime("%Y-%m-%d %H:%M"), "failure_modes": near_modes},
                "rule_violations": counts, "peaks": peak, "likely_mode": mode,
                "likely_cause": FAILURE_CAUSE.get(mode) if mode else None, "source": self.source}


def _plain(v):
    if isinstance(v, (datetime,)):
        return v.strftime("%Y-%m-%d %H:%M")
    if hasattr(v, "item"):
        return v.item()
    return v if isinstance(v, (int, float, str, type(None))) else str(v)
