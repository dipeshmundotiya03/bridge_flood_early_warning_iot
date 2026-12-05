# Highway Bridge Flood Early-Warning System (Sensor–IoT Case Study 1)

**Author:** Dipesh Kumar (B.Tech ECE, IIIT Kota)  
**Deliverables:**
- **Design Pack (PDF):** [`docs/Case1_Design_Pack.pdf`](docs/Case1_Design_Pack.pdf)
- **Presentation (PPTX):** [`docs/Case1_Flood_Warning_Presentation.pptx`](docs/Case1_Flood_Warning_Presentation.pptx)
- **Simulation Script:** [`flood_warning_sim.py`](flood_warning_sim.py)

---

## Public Data Sources & Stations
- **Downstream Gauge (Bridge Site):** USGS `01646500` — Potomac River near Wash, DC Little Falls Pump Sta (`38.9498° N, 77.1276° W`)
- **Upstream Gauge (~48 km Upriver):** USGS `01638500` — Potomac River at Point of Rocks, MD (`39.2737° N, 77.5430° W`)
- **Rainfall:** Open-Meteo Historical Weather API (hourly `precipitation` at bridge coordinates)
- **Record Window:** `2023-01-01` to `2025-01-01` (2 full years, 70,176 intervals at 15-minute resolution)

---

## Quick Start (Runs in 3 Commands)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe flood_warning_sim.py
```

**Linux / macOS:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python flood_warning_sim.py
```

*(Offline fallback mode when running without internet access: `python flood_warning_sim.py --offline`)*

---

## Key Assumptions & Verification Summary
1. **Hydraulic Thresholds:** Watch = `1.93 m`, Warning = `2.02 m` (2.0% exceedance), Danger = `3.28 m` (0.5% exceedance), HFL = `5.40 m`, Deck Bottom = `6.90 m`, Sensor Face = `6.20 m`.
2. **Train / Test Split:** Upstream lag (`165 min` / 11 steps) and linear transfer (`H_down = 0.755 * H_up(t - 165m) + 0.808`) are calibrated strictly on **Year 1** and evaluated blind on **Year 2**.
3. **Injected Field Faults (`seed=42`):** 25 single-reading debris spikes, one 12-hour stuck-sensor window, and one 6-hour sensor dropout during Flood Event #8.
4. **Results:** 8/8 Danger crossings detected (`0` misses), `120–210 min` Level 3 lead time (Target: >= 60 min), `0.00 / yr` Level 3 false alarms (Target: <= 2.0/yr).
