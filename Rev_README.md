# Data and code repository (revision 1)

**Manuscript:** Safety-bounded machine learning and genetic-algorithm pump scheduling for energy-efficient industrial hydraulic power units
**Author:** Giriraj Mannayee, School of Mechanical Engineering, Department of Design and Automation, Vellore Institute of Technology, Vellore, India

Every computed value, table and graph of the revised manuscript comes from the scripts in `code/`. **No item is measured plant data or native Automation Studio output.** Evidence classes follow manuscript Table 1 (C1 analytical, C2 reduced-order simulation, C3 parametric screening, C4 synthetic-data machine learning, C5 drawing).

## Run

```bash
pip install -r requirements.txt
cd code
python run_all.py        # about 6 min on two logical cores
```

All seeds are fixed. Repeated runs give identical CSV files except for the two latency files (`T05_forecaster_latency.csv` and the latency columns of `T12_surrogate_metrics.csv`), which depend on the computer. `environment_used.txt` records the package versions and processor of the deposited run.

## Scripts

| Script | Manuscript item | Class |
|---|---|---|
| `plant.py` | Equations 1-4 and 8; the single plant model used by all scripts | – |
| `demand.py` | Demand cycles, forecaster features, repeat rule (Equation 9) | – |
| `supervisor.py` | PLC checks: range, freshness, rate, plausibility, fallback, re-arming | – |
| `s01_design_point.py` | Section 3.1; Supplementary Tables S17-S20, S38 | C1 |
| `s02_pump_efficiency_map.py` | Figure 3; Supplementary Table S12 | C3 |
| `s03_feasibility_grid.py` | Figure 6; Supplementary Table S10 | C3 |
| `s04_sensitivity.py` | Section 3.2; Supplementary Table S14, Figure S9 | C3 |
| `s05_monte_carlo.py` | Figure 7; Tables 6 and 7 | C3 |
| `s06_demand_forecaster.py` | Sections 2.7 and 3.7; Table 5 | C4 |
| `s07_transient_benchmark.py` | Section 3.3; Table 8; Figures 8 and 9 | C2 |
| `s08_transient_sensitivity.py` | Section 3.4; Table 9; Supplementary Tables S39, S40 | C2 |
| `s09_supervisor_faults.py` | Section 3.5; Table 10; Figure 10 | C2 |
| `s10_surrogate_models.py` | Section 3.7; Tables 5 and 12; Figure 12; Supplementary Table S42 | C4 |
| `s11_surrogate_1200.py` | Supplementary Section S4, Table S24, 1,200-scenario test | C4 |
| `s12_scheduling.py` | Section 3.6; Table 11; Figure 11; Supplementary Figure S36 | C2 |
| `s13_schematics.py` | Figures 2 and 4 | C5 |
| `s14_supplement_figures.py` | Figures 1 and 5; Supplementary Figures S2-S4, S6, S7, S10-S14, S21, S22, S32-S34 | C1, C3, C5, C6 |
| `s16_fair_baselines.py` | Section 3.4; Supplementary Table S41: unloading circuit and pressure-compensated pump | C1/C2 |
| `s15_independent_check.py` | Supplementary Section S7.1: second implementation of the transient model | C2 |

File prefixes in `data/` and `figures/`: `T` main-text table, `F` main-text figure, `S` supplementary item, `R` repository addition. The workbook `Hydraulic_Supply_Data_R1.xlsx` collects the CSV files; its `INDEX` sheet lists each sheet and the item it supports.

## What changed from the first submission

| Item | First submission | Revision 1 |
|---|---|---|
| Line compressibility | Pressure gain 0.12 bar/s per L/min, equivalent to about 1,944 L at 1.4 GPa | Explicit 1.4 GPa and 5 L (46.7 bar/s per L/min); 5-20 L in the sensitivity study |
| Strategy S3 | Described as a perfect forecast; the code used the current demand and other gains than S2 | Trained forecaster, 0.10 s horizon; gains, limits and leakage compensation identical to S2 |
| Energy balance | Aggregate efficiency 0.85; shaft power exceeded electrical input in 19,511 of 20,000 samples | Electrical input derived from torque, speed, motor and drive efficiency; 0 of 20,000 samples |
| Scheduling | Constant volumetric efficiency of 0.90; schedule 695/1,389/695 rpm | Pump, valve and line leakage included; 755/1,380/755 rpm, verified in the transient model |
| Pressure valves | One valve with two different settings | RV2 (pressure-regulating, 1.10 x set-point) and RV1 (safety, 170 bar) |
| Supervisor | Described, not tested | Implemented and tested with eight injected faults; a stuck demand sensor is not detected |
| Constant-speed reference | Relief-regulated pump only | Also ideal relief, unloading circuit and pressure-compensated pump (`S41_fair_baselines.csv`) |
| Surrogates | Fixed hyperparameters; no simple baselines | Grid search on the validation scenarios (`S42_hyperparameter_search.csv`); linear, one- and three-coefficient baselines |

`S40_original_model_check.csv` reproduces the first model with an explicit volume. Results of the first submission are superseded and must not be cited.

**Earlier GA schedule.** A previous README listed 726.8 / 1,416.2 / 729.5 rpm. That run used penalty weights that were not documented and could not be reproduced. It is not used in the article.

## Licence

Code: MIT. Data, tables and figures: CC BY 4.0 (`LICENSE.txt`).
