"""Synthetic medical-equipment documentation for demos and evaluation.

All products, companies, part numbers and procedures here are fictional.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

CSS = """
body { font-family: sans-serif; font-size: 10.5pt; }
h1 { font-size: 20pt; } h2 { font-size: 15pt; } h3 { font-size: 12.5pt; }
table { border-collapse: collapse; } th, td { border: 1px solid #000; padding: 3px; font-size: 9.5pt; }
"""

VP300_PAGES = [
    """<h1>Aurelia VP-300 Volumetric Infusion Pump Service Manual</h1>
<h2>1 Introduction</h2>
<p>This manual describes service, calibration and preventive maintenance of the Aurelia VP-300 volumetric infusion pump.
It is intended for qualified biomedical engineering technicians and authorised Aurelia field service engineers.
Clinical operation is described in the VP-300 Operator Guide.</p>
<h3>1.1 Safety warnings</h3>
<p>Always disconnect the pump from the patient before entering service mode. Service mode disables all clinical alarms.
Use only Aurelia-approved spare parts; non-approved parts void the device certification. Electrostatic discharge
precautions must be observed when the rear housing is open.</p>""",
    """<h2>2 Technical specifications</h2>
<p>The following specifications apply to firmware version 5.x and later.</p>
<table>
<tr><th>Parameter</th><th>Value</th></tr>
<tr><td>Flow rate range</td><td>0.1 to 1200 mL/h</td></tr>
<tr><td>Flow accuracy</td><td>&#177;5% at 25 mL/h (nominal conditions)</td></tr>
<tr><td>Occlusion pressure levels</td><td>Low 300 mmHg, Medium 600 mmHg, High 900 mmHg</td></tr>
<tr><td>Battery</td><td>Li-ion 7.4 V, 4400 mAh, part number 300-2200</td></tr>
<tr><td>Battery runtime</td><td>8 hours at 25 mL/h</td></tr>
<tr><td>Weight</td><td>2.1 kg</td></tr>
<tr><td>Air-in-line sensor</td><td>Ultrasonic, detects single bubbles of 50 &#181;L or larger</td></tr>
</table>""",
    """<h2>3 Error codes</h2>
<p>Error codes are displayed on the main screen and recorded in the event log (Service Menu &gt; Logs).</p>
<table>
<tr><th>Code</th><th>Description</th><th>Service action</th></tr>
<tr><td>E-101</td><td>Air-in-line detected</td><td>Clear air from the set; if recurring, clean the ultrasonic sensor</td></tr>
<tr><td>E-203</td><td>Downstream occlusion</td><td>See section 4.1</td></tr>
<tr><td>E-305</td><td>Door open during infusion</td><td>Inspect door latch assembly 300-5120</td></tr>
<tr><td>E-412</td><td>Battery depleted</td><td>Connect mains power; run battery capacity test</td></tr>
<tr><td>E-517</td><td>Pumping mechanism stall (motor encoder fault)</td><td>See section 4.2</td></tr>
<tr><td>E-620</td><td>Pressure sensor calibration out of range</td><td>Perform pressure sensor calibration (section 5.2)</td></tr>
<tr><td>E-731</td><td>Internal communication fault</td><td>Replace main board 300-1100; contact Aurelia support</td></tr>
</table>""",
    """<h2>4 Troubleshooting</h2>
<h3>4.1 Persistent E-203 occlusion alarm</h3>
<p>If E-203 occurs repeatedly without a visible downstream occlusion, first confirm that all roller clamps are open and
that the administration set is not kinked. Then open Service Menu &gt; Diagnostics &gt; Pressure and read the downstream
pressure sensor with the door closed and no set loaded. A reading that deviates more than 15 mmHg from zero indicates
sensor drift: perform the pressure sensor calibration in section 5.2. If the deviation persists after calibration,
replace the pressure sensor assembly, part number 300-4520.</p>
<h3>4.2 E-517 pumping mechanism stall</h3>
<p>E-517 indicates that the motor encoder did not report the expected rotation. Power-cycle the pump. If the error
returns, run the motor test in Service Menu &gt; Diagnostics &gt; Motor. A failed motor test requires replacement of the
pumping mechanism assembly, part number 300-4410. Do not attempt to repair the encoder disc.</p>""",
    """<h2>5 Calibration</h2>
<h3>5.1 Required equipment</h3>
<p>Calibrated pressure gauge with range 0 to 1500 mmHg and accuracy of 1% or better; infusion device analyser;
Aurelia calibration test set, part number 300-9001; laboratory scale with 0.01 g resolution for gravimetric tests.</p>
<h3>5.2 Pressure sensor calibration procedure</h3>
<p>1. Enter service mode by holding the INFO and POWER keys together for 5 seconds, then enter service code 3-1-4-7.</p>
<p>2. Select Calibration &gt; Pressure Sensor and load the calibration test set 300-9001 connected to the reference gauge.</p>
<p>3. Vent the line to atmosphere and confirm the zero point when the reading is stable.</p>
<p>4. Apply 600 mmHg from the reference gauge and confirm the span point when the reading is stable.</p>
<p>5. Verify at 300 mmHg and 900 mmHg. The displayed pressure must be within plus or minus 10 mmHg of the reference.</p>
<p>6. Save the calibration and record the result in the device service history.</p>
<h3>5.3 Flow accuracy verification</h3>
<p>Run the pump at 25 mL/h for 60 minutes into a beaker on the laboratory scale. The delivered volume must be within
5% of 25 mL (23.75 to 26.25 mL). Repeat after any pumping mechanism replacement.</p>""",
    """<h2>6 Preventive maintenance</h2>
<h3>6.1 Maintenance schedule</h3>
<table>
<tr><th>Interval</th><th>Task</th></tr>
<tr><td>Every 12 months</td><td>Flow accuracy verification (5.3), occlusion pressure test, electrical safety test per IEC 62353, battery capacity test</td></tr>
<tr><td>Every 24 months</td><td>Replace battery pack 300-2200</td></tr>
<tr><td>Every 5 years</td><td>Replace door latch assembly 300-5120 and pumping mechanism assembly 300-4410</td></tr>
</table>
<h3>6.2 Battery replacement</h3>
<p>Remove the four T10 screws from the battery cover on the rear housing. Disconnect the battery connector J12 by pressing
the latch. Insert the new battery pack 300-2200, reconnect J12 and refit the cover (torque 0.6 Nm). Charge for 6 hours
before returning the pump to clinical use, then run the battery capacity test.</p>""",
    """<h2>7 Cleaning and disinfection</h2>
<p>Clean external surfaces after each patient use with a soft cloth moistened with an approved agent. Approved agents:
70% isopropyl alcohol, 0.5% sodium hypochlorite solution, and quaternary ammonium wipes. Do not use acetone or other
ketone solvents: they damage the door window. Never immerse the pump or spray liquid into the air-in-line sensor.</p>""",
]

PM12_SECTIONS: list[tuple[str, list[tuple[str, object]]]] = [
    ("Overview", [
        ("p", "The Meridian PM-12 is a modular bedside patient monitor measuring ECG, SpO2, non-invasive blood pressure (NIBP) "
              "and temperature. This guide covers alarm troubleshooting, calibration and module replacement for biomedical engineers."),
    ]),
    ("Alarm reference", [
        ("p", "Technical alarms indicate equipment problems rather than patient conditions."),
        ("table", [
            ["Alarm message", "Priority", "Likely cause", "Action"],
            ["SpO2 PROBE OFF", "Medium", "Sensor detached or faulty cable", "Reattach sensor; replace cable MX-2210 if intermittent"],
            ["NIBP CUFF LEAK", "Medium", "Leaking cuff, hose or connector", "Run NIBP leak test; replace cuff or hose"],
            ["ECG LEADS OFF", "Low", "Electrode or lead wire disconnected", "Check electrodes and lead set"],
            ["BATTERY LOW", "High", "Less than 10 minutes of runtime remaining", "Connect mains power"],
            ["TEMP SENSOR FAULT", "Medium", "Open or shorted temperature probe", "Replace probe"],
        ]),
    ]),
    ("NIBP calibration and leak test", [
        ("p", "Calibration requires a reference manometer with accuracy of 0.5 mmHg and a 500 mL test volume."),
        ("list", [
            "Enter Maintenance mode with password 2-0-2-6.",
            "Select NIBP > Static Pressure Check.",
            "Compare the displayed pressure with the manometer at 0, 50 and 200 mmHg; tolerance is plus or minus 3 mmHg.",
            "If out of tolerance, select NIBP > Calibrate and follow the on-screen prompts.",
        ]),
        ("p", "Leak test: inflate the test volume to 250 mmHg. The pressure drop must be less than 6 mmHg per minute."),
    ]),
    ("SpO2 module replacement", [
        ("p", "Power off the monitor and disconnect mains. Remove the module bay cover. Unplug the SpO2 module MX-1207 from "
              "the backplane, insert the replacement module and perform the SpO2 functional test using a pulse oximeter simulator."),
    ]),
    ("Battery maintenance", [
        ("p", "The PM-12 uses an 11.1 V lithium-ion battery. Replace the battery every 3 years or when runtime on a full charge "
              "falls below 1 hour."),
    ]),
    ("Software updates", [
        ("p", "Software is updated from a USB drive via Maintenance > Software Update. Version 4.2.1 fixes the false "
              "NIBP OVERPRESSURE alarm that occurred with neonatal cuffs. Always export the configuration before updating."),
    ]),
]

AV9_HTML = """<!doctype html>
<html><head><title>Halcyon AV-9 Ventilator Field Troubleshooting Bulletin</title></head>
<body>
<nav>Home | Products | Support</nav>
<h1>Halcyon AV-9 Ventilator — Field Troubleshooting Bulletin FB-AV9-07</h1>
<p>This bulletin is for field service engineers. It supplements the AV-9 Service Manual.</p>
<h2>Oxygen sensor drift</h2>
<p>If the measured FiO2 deviates by more than 3 percentage points from the set value, perform a two-point oxygen
sensor calibration at 21% and 100% oxygen from Utilities &gt; Calibration &gt; O2 Sensor. If calibration fails or drift
returns within 7 days, replace the galvanic oxygen cell, part number HV-0221. The oxygen cell must be replaced every
12 months regardless of performance.</p>
<h2>High pressure alarm during self-test</h2>
<p>A high pressure alarm during the pre-use self-test is usually caused by a stiff or incorrectly seated expiratory
valve membrane. Remove the expiratory valve, inspect the membrane for wrinkles, reseat it and repeat the self-test.
Replace the membrane (HV-0450) if it is torn or deformed.</p>
<h2>Turbine alarm codes</h2>
<table>
<caption>Turbine fault codes</caption>
<tr><th>Code</th><th>Meaning</th><th>Action</th></tr>
<tr><td>T-11</td><td>Turbine speed below target</td><td>Check inlet filter HV-0310 for blockage</td></tr>
<tr><td>T-12</td><td>Turbine speed above target</td><td>Check for circuit leak</td></tr>
<tr><td>T-13</td><td>Turbine current high</td><td>Replace turbine assembly HV-0900</td></tr>
<tr><td>T-14</td><td>Turbine overheat (above 70 &#176;C)</td><td>Clean cooling fan filter; verify fan operation; allow 30 minutes cool-down</td></tr>
</table>
<h2>Tools required</h2>
<ul><li>Gas flow analyser</li><li>Calibration gas: 100% oxygen</li><li>Torx T20 driver</li></ul>
<footer>Copyright Halcyon Respiratory (fictional)</footer>
</body></html>
"""

VP300_QUICKREF = """# Aurelia VP-300 Clinical Quick Reference

## Responding to alarms

### E-101 Air-in-line
Stop the infusion, close the roller clamp, remove the set from the pump and prime the air out of the line. Reload the
set and restart. If the alarm repeats, contact biomedical engineering.

### E-203 Downstream occlusion
Check the patient line for closed clamps, kinks or a blocked cannula. Resolve the cause and press RESUME. Do not
increase the occlusion pressure level to silence repeated alarms; contact biomedical engineering instead.

## Cleaning between patients
Wipe the pump with 70% isopropyl alcohol or a quaternary ammonium wipe. Do not use acetone.
"""

FSN_NOTICE = """# Field Safety Notice FSN-2026-014 — CONFIDENTIAL

## Affected devices
Aurelia VP-300 infusion pumps with serial numbers VP3-24A0001 to VP3-24A2500.

## Issue
The door latch spring may fatigue prematurely, causing intermittent E-305 (door open during infusion) alarms and
interruption of therapy.

## Required action
Replace the door latch assembly, part number 300-5120, on all affected units by 31 March 2027. Record the serial
number and completion date in the recall tracking system. Until replaced, inspect the latch at every PM visit.
"""


@dataclass
class SampleDoc:
    path: Path
    external_id: str
    acl: list[str]
    title: str | None = None


def _render_pdf(pages: list[str], dest: Path) -> None:
    import io

    import pymupdf

    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (55, 70, -55, -70)
    buf = io.BytesIO()
    writer = pymupdf.DocumentWriter(buf)
    for html in pages:
        story = pymupdf.Story(html=html, user_css=CSS)
        more = 1
        while more:
            dev = writer.begin_page(mediabox)
            more, _ = story.place(where)
            story.draw(dev)
            writer.end_page()
    writer.close()

    doc = pymupdf.open(stream=buf.getvalue(), filetype="pdf")
    total = doc.page_count
    # A simple diagram image for the battery section (exercises image extraction)
    fig = pymupdf.open()
    fp = fig.new_page(width=240, height=120)
    fp.draw_rect(pymupdf.Rect(10, 10, 230, 110), color=(0, 0, 0), fill=(0.85, 0.9, 1))
    fp.draw_rect(pymupdf.Rect(60, 40, 180, 80), color=(0, 0, 0), fill=(0.6, 0.8, 0.6))
    fp.insert_text((70, 65), "Battery 300-2200 / J12", fontsize=10)
    png = fp.get_pixmap(dpi=150).tobytes("png")
    for i, page in enumerate(doc):
        page.insert_text((55, 40), "Aurelia VP-300 Service Manual - Rev C - Confidential", fontsize=8, color=(0.3, 0.3, 0.3))
        page.insert_text((270, 815), f"Page {i + 1} of {total}", fontsize=8, color=(0.3, 0.3, 0.3))
        if "6.2 Battery replacement" in page.get_text():
            page.insert_image(pymupdf.Rect(150, 560, 390, 680), stream=png)
            page.insert_text((150, 695), "Figure 6-1 Battery compartment and connector J12", fontsize=9)
    doc.set_metadata({"title": "Aurelia VP-300 Volumetric Infusion Pump Service Manual", "author": "Aurelia Medical (fictional)"})
    doc.save(str(dest))
    doc.close()


def _render_docx(dest: Path) -> None:
    from docx import Document

    d = Document()
    d.core_properties.title = "Meridian PM-12 Patient Monitor Technical Service Guide"
    d.add_heading("Meridian PM-12 Patient Monitor Technical Service Guide", level=0)
    for i, (heading, blocks) in enumerate(PM12_SECTIONS):
        if i:
            d.add_page_break()
        d.add_heading(heading, level=1)
        for kind, content in blocks:
            if kind == "p":
                d.add_paragraph(str(content))
            elif kind == "list":
                for item in content:  # type: ignore[union-attr]
                    d.add_paragraph(item, style="List Number")
            elif kind == "table":
                rows = content  # type: ignore[assignment]
                t = d.add_table(rows=len(rows), cols=len(rows[0]))
                t.style = "Table Grid"
                for r, row in enumerate(rows):
                    for c, val in enumerate(row):
                        t.cell(r, c).text = val
    d.save(str(dest))


def generate_samples(dest: Path) -> list[SampleDoc]:
    dest.mkdir(parents=True, exist_ok=True)
    docs = [
        SampleDoc(dest / "aurelia-vp300-service-manual.pdf", "vp300-service-manual", ["group:biomed", "group:field-service"]),
        SampleDoc(dest / "meridian-pm12-technical-guide.docx", "pm12-technical-guide", ["group:biomed"]),
        SampleDoc(dest / "halcyon-av9-field-bulletin.html", "av9-field-bulletin", ["group:field-service"]),
        SampleDoc(dest / "vp300-clinical-quick-reference.md", "vp300-quick-reference", ["*"]),
        SampleDoc(dest / "fsn-2026-014-recall-notice.md", "fsn-2026-014", ["group:quality"]),
    ]
    _render_pdf(VP300_PAGES, docs[0].path)
    _render_docx(docs[1].path)
    docs[2].path.write_text(AV9_HTML, encoding="utf-8")
    docs[3].path.write_text(VP300_QUICKREF, encoding="utf-8")
    docs[4].path.write_text(FSN_NOTICE, encoding="utf-8")
    return docs


EVAL_CASES = [
    {"id": "spec-flow", "query": "What is the flow rate range of the VP-300?", "relevant": [{"doc": "vp300-service-manual", "contains": "0.1 to 1200 mL/h"}]},
    {"id": "spec-battery", "query": "VP-300 battery voltage and capacity", "relevant": [{"doc": "vp300-service-manual", "contains": "4400 mAh"}]},
    {"id": "code-e517", "query": "E-517", "relevant": [{"doc": "vp300-service-manual", "contains": "E-517"}]},
    {"id": "code-e620", "query": "what does error E-620 mean", "relevant": [{"doc": "vp300-service-manual", "contains": "Pressure sensor calibration out of range"}]},
    {"id": "occlusion-persistent", "query": "pump keeps alarming downstream occlusion but tubing looks fine", "relevant": [{"doc": "vp300-service-manual", "section": "4.1", "contains": "15 mmHg"}]},
    {"id": "service-mode", "query": "how do I enter service mode on the infusion pump", "relevant": [{"doc": "vp300-service-manual", "contains": "3-1-4-7"}]},
    {"id": "pressure-cal-tolerance", "query": "pressure sensor calibration tolerance", "relevant": [{"doc": "vp300-service-manual", "contains": "10 mmHg"}]},
    {"id": "flow-verification", "query": "gravimetric flow accuracy test acceptance range", "relevant": [{"doc": "vp300-service-manual", "contains": "23.75"}]},
    {"id": "pm-schedule", "query": "how often should the VP-300 battery be replaced", "relevant": [{"doc": "vp300-service-manual", "contains": "Every 24 months"}]},
    {"id": "battery-torque", "query": "battery cover screw torque", "relevant": [{"doc": "vp300-service-manual", "contains": "0.6 Nm"}]},
    {"id": "cleaning-acetone", "query": "can I clean the pump with acetone", "relevant": [{"doc": "vp300-service-manual", "contains": "acetone"}, {"doc": "vp300-quick-reference", "contains": "acetone"}]},
    {"id": "nibp-leak", "query": "NIBP leak test acceptance criteria", "relevant": [{"doc": "pm12-technical-guide", "contains": "6 mmHg per minute"}]},
    {"id": "nibp-static", "query": "Meridian monitor blood pressure calibration tolerance", "relevant": [{"doc": "pm12-technical-guide", "contains": "3 mmHg"}]},
    {"id": "spo2-probe-off", "query": "SpO2 PROBE OFF alarm action", "relevant": [{"doc": "pm12-technical-guide", "contains": "MX-2210"}]},
    {"id": "pm12-software", "query": "which software version fixes false overpressure alarm with neonatal cuffs", "relevant": [{"doc": "pm12-technical-guide", "contains": "4.2.1"}]},
    {"id": "o2-cell", "query": "ventilator FiO2 reading drifting", "relevant": [{"doc": "av9-field-bulletin", "contains": "HV-0221"}]},
    {"id": "t14", "query": "T-14", "relevant": [{"doc": "av9-field-bulletin", "contains": "overheat"}]},
    {"id": "selftest-hp", "query": "high pressure alarm during ventilator self test", "relevant": [{"doc": "av9-field-bulletin", "contains": "expiratory valve"}]},
    {"id": "recall-serials", "query": "which VP-300 serial numbers are affected by the door latch recall", "relevant": [{"doc": "fsn-2026-014", "contains": "VP3-24A0001"}]},
]


def write_eval_dataset(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"dataset_name": "medical-equipment-v1", "k": 5, "cases": EVAL_CASES}, indent=2), encoding="utf-8")
    return dest


DEMO_USERS = [
    {"user_id": "anita.biomed", "groups": ["biomed"], "role": "reader", "name": "Biomedical engineer"},
    {"user_id": "farid.field", "groups": ["field-service"], "role": "reader", "name": "Field service engineer"},
    {"user_id": "nora.nurse", "groups": ["clinical"], "role": "reader", "name": "Clinical user"},
    {"user_id": "quinn.quality", "groups": ["quality", "biomed"], "role": "reader", "name": "Quality manager"},
    {"user_id": "copilot-gateway", "groups": [], "role": "service", "name": "Service key for MCP/app integrations"},
]
