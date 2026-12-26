"""Shared constants, output folders and plotting style for the repository scripts.

All quantities follow the manuscript "Safety-bounded machine learning and genetic-algorithm
pump scheduling for energy-efficient industrial hydraulic power units", revision 1. Plant physics is in plant.py.
Units: pressure bar, flow L/min, speed rpm, power kW, energy kWh, torque N·m.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
for _d in (DATA, FIG):
    _d.mkdir(parents=True, exist_ok=True)

BORE, ROD, STROKE = 0.080, 0.045, 0.300   # m
K_L_T = {30: 0.032, 50: 0.040, 70: 0.052}  # pump leakage, L/min per bar, by oil temperature (Section 2.8)

# Colour-blind-safe palette (Okabe-Ito)
COL = {"S1": "#0072B2", "S2": "#E69F00", "S3": "#009E73",
       "GA": "#009E73", "DE": "#CC79A7", "PSO": "#D55E00", "GRID": "#56B4E9",
       "RF": "#0072B2", "XGB": "#E69F00", "MLP": "#009E73", "grey": "#7F7F7F", "ORA": "#CC79A7"}
LS = {"S1": "-", "S2": "--", "S3": "-.", "ORA": ":"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
        "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "axes.linewidth": 0.9, "lines.linewidth": 1.5,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "legend.frameon": False, "savefig.dpi": 300,
        "savefig.bbox": "tight", "axes.titlelocation": "left",
    })


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def write(df, name, index=False):
    df.to_csv(DATA / f"{name}.csv", index=index)
    return df
