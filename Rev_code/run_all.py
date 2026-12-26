"""Run every analysis, then collect all CSV outputs into one Excel workbook.
Usage:  cd code && python run_all.py"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time, platform, importlib
import pandas as pd
from common import DATA, ROOT
import s01_design_point, s02_pump_efficiency_map, s03_feasibility_grid, s04_sensitivity, s05_monte_carlo, s06_demand_forecaster
import s07_transient_benchmark, s08_transient_sensitivity, s09_supervisor_faults, s10_surrogate_models, s11_surrogate_1200, s12_scheduling, s13_schematics, s14_supplement_figures, s15_independent_check, s16_fair_baselines

# s12 needs the power surrogate of s10; s07 needs the tuned transition shape of s12
STEPS = [s01_design_point, s02_pump_efficiency_map, s03_feasibility_grid, s04_sensitivity, s05_monte_carlo, s06_demand_forecaster, s10_surrogate_models,
         s11_surrogate_1200, s12_scheduling, s07_transient_benchmark, s08_transient_sensitivity, s09_supervisor_faults, s13_schematics, s14_supplement_figures, s15_independent_check, s16_fair_baselines]

DESCR = {"S41": "Supp. Table S41 - fairer constant-speed references (C1/C2)", "S42": "Supp. Table S42 - hyperparameter search (C4)", "S07": "Supp. Section S7.1 - independent check of the transient model (C2)", 
    "S38": "Supp. Table S38 - operating points (C1)", "S17": "Supp. Table S17 - cylinder (C1)", "S18": "Supp. Table S18 - pump torque (C1)", "S19": "Supp. Table S19 - pump delivery (C1)",
    "S20": "Supp. Table S20 - electrical input vs motor and drive efficiency (C1)", "des": "Section 3.1 - design point (C1)", "S12": "Supp. Table S12 - pump loss model (C3)",
    "F03": "Figure 3 - efficiency grid (C3)", "F06": "Figure 6 - feasibility grid (C3)", "S10": "Supp. Table S10 - feasibility summaries (C3)", "S14": "Supp. Table S14 - one-at-a-time sensitivity (C3)",
    "F07": "Figure 7 - Monte Carlo samples (C3)", "T07": "Table 7 - Monte Carlo summary and energy-balance checks (C3)", "T05": "Table 5 and Section 2.7 - forecaster and surrogate partitions, selection, test (C4)",
    "T08": "Table 8 - transient metrics, paired differences, supervisor codes (C2)", "F08": "Figure 8 - transient time series (C2)", "F09": "Figure 9 and Section 3.3 - timing jitter and unseen recipes (C2)",
    "T09": "Table 9 - sensitivity of the saving (C2)", "S39": "Supp. Table S39 - relief setting (C2)", "S40": "Supp. Table S40 - model of the original submission with explicit volume (C2)",
    "T10": "Table 10 - fault injection (C2)", "F10": "Figure 10 - supervisor log (C2)", "T11": "Table 11 - static, verified and dynamic schedules (C2)", "F11": "Supp. Figure S36B - dynamic convergence (C2)",
    "S36": "Supp. Figure S36A - static convergence (C2)", "T12": "Table 12 - surrogate metrics (C4)", "F12": "Figure 12 - surrogate dataset, predictions, importance (C4)",
    "S21": "Supp. S4.2 - 1,200-scenario dataset and predictions (C4)", "S24": "Supp. Table S24 - 1,200-scenario metrics (C4)"}


def cpu():
    try: return next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l) + f", {os.cpu_count()} logical cores"
    except Exception: return platform.processor()


def build_workbook():
    files = sorted(DATA.glob("*.csv"))
    xl = ROOT / "Hydraulic_Supply_Data_R1.xlsx"
    index = []
    with pd.ExcelWriter(xl, engine="openpyxl") as w:
        for f in files:
            df = pd.read_csv(f)
            sheet = f.stem[:31]
            df.to_excel(w, sheet_name=sheet, index=False)
            ws = w.sheets[sheet]; ws.freeze_panes = "A2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(max(len(str(col[0].value)) + 2, 10), 40)
            index.append([sheet, f.name, len(df), DESCR.get(f.stem[:3], "")])
        idx = pd.DataFrame(index, columns=["sheet", "csv_file", "rows", "content (evidence class)"])
        idx.to_excel(w, sheet_name="INDEX", index=False)
        w.book.move_sheet("INDEX", offset=-len(w.book.sheetnames) + 1)
        ws = w.sheets["INDEX"]
        for c, wd in zip("ABCD", (34, 40, 8, 70)): ws.column_dimensions[c].width = wd
    return xl, idx


if __name__ == "__main__":
    t0 = time.time()
    for s in STEPS:
        t = time.time(); s.run(); print(f"{s.__name__:34s} done in {time.time()-t:6.1f} s")
    xl, idx = build_workbook()
    vers = {m: importlib.import_module(m).__version__ for m in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "matplotlib"]}
    (ROOT / "environment_used.txt").write_text(f"Python {platform.python_version()}\n" + "\n".join(f"{k} {v}" for k, v in vers.items()) + "\nCPU " + cpu() + "\n")
    print(f"workbook: {xl.name} ({len(idx)} sheets); total {time.time()-t0:.1f} s")
