"""Generate a realistic, fully synthetic maintenance dataset.

Line: fictional fuel-injector assembly line with six stations (ST10-ST60).
Output:
  data/incidents.jsonl   - 72 historical maintenance tickets (24 fault patterns x 3 variants)
  data/manuals/*.md      - short troubleshooting manuals per station
The data is invented for demo purposes; it contains no real Bosch information.
"""
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)
ROOT = Path(__file__).parent
ONT = json.loads((ROOT / "ontology.json").read_text(encoding="utf-8"))
E = ONT["entities"]

# Each fault pattern: station, component, fault type, symptoms, root cause, error code, fix.
TEMPLATES = [
    ("T01", "ST10", "force_sensor", "sensor", ["force_nok", "drift"], "calibration", "E1101",
     "Recalibrated the load cell against the reference sensor and corrected the zero offset in the PLC."),
    ("T02", "ST10", "press_cylinder", "mechanical", ["force_nok", "position_error"], "wear", "E1102",
     "Replaced the worn guide bushing of the servo press and re-lubricated the ram."),
    ("T03", "ST10", "force_sensor", "sensor", ["timeout"], "cable_damage", "E1103",
     "Replaced the sensor cable inside the drag chain; added strain relief."),
    ("T04", "ST20", "nutrunner", "screw_handling", ["torque_nok"], "wear", "E2101",
     "Replaced the worn screw bit and checked the spindle torque transducer."),
    ("T05", "ST20", "screw_feeder", "screw_handling", ["screw_jam", "missing_screw"], "contamination", "E2102",
     "Cleaned the feeder rail and removed mixed-in wrong screws from the bowl."),
    ("T06", "ST20", "nutrunner", "communication", ["comm_loss", "timeout"], "loose_connector", "E2103",
     "Re-seated and locked the connector between spindle and tightening controller."),
    ("T07", "ST20", "nutrunner", "software", ["torque_nok"], "wrong_parameter", "E2104",
     "Restored the correct tightening program after product changeover; added changeover checklist step."),
    ("T08", "ST30", "protective_glass", "quality", ["weld_spatter", "low_power"], "contamination", "E3101",
     "Replaced the contaminated protective glass and adjusted the cross-jet air knife."),
    ("T09", "ST30", "laser_source", "sensor", ["low_power", "overheating"], "cooling", "E3102",
     "Refilled the chiller, cleaned the coolant filter and verified flow rate."),
    ("T10", "ST30", "laser_source", "software", ["crash"], "firmware", "E3103",
     "Rolled back laser firmware to the validated version; vendor ticket opened."),
    ("T11", "ST40", "test_seal", "mechanical", ["leak_fail", "false_reject"], "wear", "E4101",
     "Replaced the worn O-ring of the test adapter; set replacement interval to 50k cycles."),
    ("T12", "ST40", "pressure_sensor", "sensor", ["drift", "false_reject"], "calibration", "E4102",
     "Recalibrated the pressure transducer with the master leak."),
    ("T13", "ST40", "pressure_sensor", "sensor", ["leak_fail"], "contamination", "E4103",
     "Cleaned the test port; oil residue from washing step had entered the pressure line."),
    ("T14", "ST40", "test_seal", "quality", ["leak_fail"], "misalignment", "E4104",
     "Root cause upstream: weld seam offset at ST30 caused by a misaligned clamping fixture. Realigned the ST30 fixture."),
    ("T15", "ST50", "ring_light", "sensor", ["false_reject"], "wear", "E5101",
     "Replaced the aged LED ring light and re-taught the exposure time."),
    ("T16", "ST50", "camera", "sensor", ["blurry_image", "false_reject"], "misalignment", "E5102",
     "Refocused the camera and secured the loosened camera mount."),
    ("T17", "ST50", "camera", "communication", ["comm_loss", "timeout"], "cable_damage", "E5103",
     "Replaced the damaged GigE cable; rerouted away from robot motion range."),
    ("T18", "ST60", "gripper", "mechanical", ["part_drop"], "vacuum_leak", "E6101",
     "Replaced the cracked suction cup and the leaking vacuum hose."),
    ("T19", "ST60", "servo_axis", "motion", ["position_error", "overheating"], "wear", "E6102",
     "Replaced the worn gearbox bearing of the axis; checked motor current."),
    ("T20", "ST60", "servo_axis", "communication", ["comm_loss"], "loose_connector", "E6103",
     "Fixed the loose PROFINET connector on the servo drive."),
    ("T21", "LINE", "plc", "software", ["crash", "timeout"], "firmware", "E9101",
     "Installed PLC firmware patch; watchdog timeout was caused by a known firmware bug."),
    ("T22", "LINE", "profinet", "communication", ["comm_loss", "timeout"], "cable_damage", "E9102",
     "Replaced damaged patch cable at the line switch; port errors cleared."),
    ("T23", "ST60", "gripper", "motion", ["position_error", "part_drop"], "wrong_parameter", "E6104",
     "Corrected the robot teach point after product changeover."),
    ("T24", "ST20", "screw_feeder", "screw_handling", ["missing_screw"], "vacuum_leak", "E2105",
     "Replaced the leaking vacuum hose of the screw pick-up nozzle."),
]

TECHS = ["Tech-A", "Tech-B", "Tech-C", "Tech-D", "Tech-E"]
SHIFTS = ["early", "late", "night"]


def pick(etype, key, avoid_first=False):
    forms = E[etype][key]
    pool = forms[1:] if avoid_first and len(forms) > 1 else forms
    return random.choice(pool)


def describe(t, variant):
    tid, st, comp, ftype, symptoms, cause, code, fix = t
    st_txt = pick("station", st, avoid_first=(variant == 1))
    comp_txt = pick("component", comp)
    sym_txt = " and ".join(pick("symptom", s) for s in symptoms)
    cause_txt = pick("cause", cause)
    # variant 0: full ticket with code; variant 1: no code, different wording; variant 2: terse German-English mix
    if variant == 0:
        title = f"{st_txt}: {sym_txt} at {comp_txt} ({code})"
        body = (f"Operator reported {sym_txt} on {comp_txt}. Error {code} on HMI. "
                f"Line stopped for inspection. Found {cause_txt}.")
    elif variant == 1:
        title = f"{sym_txt.capitalize()} - {comp_txt}"
        body = (f"Recurring {sym_txt} during shift. Maintenance checked {comp_txt} at {st_txt}. "
                f"Diagnosis: {cause_txt}.")
    else:
        de_st = E["station"][st][-1]
        de_comp = E["component"][comp][-1]
        de_sym = " / ".join(E["symptom"][s][-1] for s in symptoms)
        title = f"{de_st}: {de_sym}"
        body = f"{de_comp} - {de_sym}. Ursache: {E['cause'][cause][-1]}. Code {code}."
    return title, body


def main():
    start = datetime(2025, 1, 6)
    incidents = []
    n = 1
    for t in TEMPLATES:
        for v in range(3):
            title, body = describe(t, v)
            incidents.append({
                "id": f"INC-{n:04d}",
                "pattern": t[0],                # ground-truth fault pattern (used only for evaluation)
                "date": (start + timedelta(days=random.randint(0, 600))).strftime("%Y-%m-%d"),
                "shift": random.choice(SHIFTS),
                "technician": random.choice(TECHS),
                "downtime_min": random.choice([15, 25, 40, 60, 90, 120, 180]),
                "title": title,
                "description": body,
                "fix": t[7],
            })
            n += 1
    random.shuffle(incidents)
    with open(ROOT / "incidents.jsonl", "w", encoding="utf-8") as f:
        for inc in incidents:
            f.write(json.dumps(inc, ensure_ascii=False) + "\n")
    print(f"wrote {len(incidents)} incidents")
    write_manuals()


STATION_INFO = {
    "ST10": "Press-fit station: servo press inserts the valve body into the injector housing with force monitoring.",
    "ST20": "Screwdriving station: EC nutrunner tightens four M4 screws with torque/angle monitoring; screws are supplied by a bowl feeder with vacuum pick-up.",
    "ST30": "Laser welding station: fiber laser welds the housing seam; a protective glass shields the optics.",
    "ST40": "Leak test station: pressure-decay test with air at 6 bar through a sealing adapter.",
    "ST50": "Vision inspection: GigE camera with LED ring light checks seam geometry and part presence.",
    "ST60": "Handling robot: 3-axis gantry with vacuum gripper unloads parts to the tray.",
    "LINE": "Line control: central PLC and PROFINET network connecting all stations.",
}


def write_manuals():
    out = ROOT / "manuals"
    out.mkdir(exist_ok=True)
    for st, info in STATION_INFO.items():
        rows = [t for t in TEMPLATES if t[1] == st]
        lines = [f"# Troubleshooting manual - {E['station'][st][1 if st != 'LINE' else 0].title()} ({st})", "",
                 info, "", "| Error code | Symptom | Component | Typical cause | Action |",
                 "|---|---|---|---|---|"]
        for tid, _, comp, ftype, syms, cause, code, fix in rows:
            sym = ", ".join(E["symptom"][s][0] for s in syms)
            lines.append(f"| {code} | {sym} | {E['component'][comp][0]} | {E['cause'][cause][0]} | {fix} |")
        (out / f"{st}_manual.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(STATION_INFO)} manuals")


if __name__ == "__main__":
    main()
