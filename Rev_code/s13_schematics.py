"""Schematics: hydraulic circuit (Figure 2) and supervisory architecture (Figure 4); evidence class C5."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from matplotlib.patches import Circle, Rectangle, Polygon, FancyBboxPatch
K = dict(color="k", lw=1.3, solid_capstyle="round")


def circuit():
    fig, a = plt.subplots(figsize=(7.09, 8.3)); a.set_xlim(0, 100); a.set_ylim(0, 117); a.set_aspect("equal"); a.axis("off")
    L = lambda *p, **k: a.plot(*zip(*p), **(K | k)); T = lambda x, y, s, **k: a.text(x, y, s, **(dict(fontsize=7.5, ha="center", va="center") | k))
    def arrow(x0, y0, x1, y1, **k): a.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=1, color="k", shrinkA=0, shrinkB=0, mutation_scale=8) | k)
    def tank(x, y): L((x - 3, y + 2), (x - 3, y), (x + 3, y), (x + 3, y + 2))
    def tag(x, y, s): a.add_patch(Circle((x, y), 2.7, fc="#E8F1FA", ec="#0072B2", lw=1.1, zorder=5)); T(x, y, s, fontsize=7, color="#0072B2", fontweight="bold", zorder=6)
    def sig(*p): a.plot(*zip(*p), color="#0072B2", lw=.8, ls=(0, (3, 2)), zorder=1)
    def filt(x, y): a.add_patch(Polygon([(x, y + 3.5), (x + 3.5, y), (x, y - 3.5), (x - 3.5, y)], fc="w", ec="k", lw=1.2, zorder=3)); a.plot([x - 3.5, x + 3.5], [y, y], "k--", lw=.9, zorder=4)
    def meter(x, y): a.add_patch(Circle((x, y), 2.6, fc="w", ec="k", lw=1.2, zorder=3)); a.plot([x - 1, x - 1], [y - 1.6, y + 1.6], "k", lw=1, zorder=4); a.plot([x + 1, x + 1], [y - 1.6, y + 1.6], "k", lw=1, zorder=4)
    def relief(x, y, name, txt):
        L((x, 60), (x, y + 4)); a.add_patch(Rectangle((x - 4, y - 4), 8, 8, fc="w", ec="k", lw=1.2, zorder=3)); arrow(x - 1.5, y + 3.4, x - 1.5, y - 3.4, zorder=5)
        a.plot([x, x, x - 6.2, x - 6.2, x - 4], [57.5, 57.5, 57.5, y, y], "k--", lw=.8); xs = np.linspace(x + 4, x + 9, 9); a.plot(xs, y + np.array([0, 1.4, -1.4, 1.4, -1.4, 1.4, -1.4, 1.4, 0]), "k", lw=1); arrow(x + 5, y - 3, x + 8.4, y + 3)
        L((x, y - 4), (x, 27)); tank(x, 25); T(x + 5, y - 7.5, f"{name}\n{txt}", fontsize=7, ha="left")
    # tank line, pump and drive
    L((20, 8), (20, 18)); filt(20, 14); a.add_patch(Rectangle((8, 2), 84, 6.2, fc="#FFF6DD", ec="none", zorder=0)); L((8, 9.5), (8, 2), (92, 2), (92, 9.5)); a.plot([8, 92], [8.2, 8.2], color="#C58B00", lw=.9)
    T(52, 5, "Reservoir, 100 L, ISO VG 46 mineral oil"); T(26, 14, "Suction filter", ha="left", fontsize=7)
    a.add_patch(Circle((20, 30), 6, fc="w", ec="k", lw=1.3, zorder=3)); a.add_patch(Polygon([(20, 36), (17.8, 32.4), (22.2, 32.4)], fc="k", zorder=4)); L((20, 17.5), (20, 24)); T(20, 28.2, "40 cm³/rev", fontsize=6, zorder=5)
    T(27.5, 22.5, "Gear pump", fontsize=7); L((14, 30.7), (10.6, 30.7), lw=.9); L((14, 29.3), (10.6, 29.3), lw=.9); a.add_patch(Circle((6, 30), 4.6, fc="w", ec="k", lw=1.3)); T(6, 30, "M\n3~", fontsize=7); T(6, 23, "18.5 kW", fontsize=7)
    a.add_patch(Rectangle((1, 42), 10, 6, fc="w", ec="k", lw=1.2)); T(6, 45, "VFD"); L((6, 42), (6, 34.6), lw=1); L((6, 48), (6, 53), lw=1); T(6, 60.5, "3~ supply", fontsize=7); tag(6, 55.6, "M1"); tag(12.5, 36.8, "N1"); sig((12.3, 34.2), (12.3, 30.7))
    # delivery line: check valve, F1, P1, pressure line
    L((20, 36), (20, 60)); a.add_patch(Circle((20, 42), 1.7, fc="w", ec="k", lw=1.1, zorder=3)); a.plot([17.8, 20, 22.2], [41.4, 38.8, 41.4], "k", lw=1.1, zorder=4); T(24, 41.5, "CV1", fontsize=7, ha="left"); meter(20, 52); tag(28, 52, "F1"); sig((22.6, 52), (25.3, 52))
    L((20, 60), (70, 60)); a.plot([20], [60], "ko", ms=3); tag(20, 67, "P1"); sig((20, 60), (20, 64.3))
    relief(37, 46, "RV2", "regulating valve\n1.10 × set-point\n(110 bar)"); relief(60, 46, "RV1", "safety relief\n170 bar"); [a.plot([x], [60], "ko", ms=3) for x in (37, 60)]
    # F2 in series with the pressure line
    L((70, 60), (70, 76)); meter(70, 66.5); tag(79, 66.5, "F2"); sig((72.6, 66.5), (76.3, 66.5)); a.plot([70], [72], "ko", ms=3); tag(61.5, 72, "P2"); sig((70, 72), (64.2, 72))
    # 4/3 proportional valve (tandem positions drawn: parallel, closed centre, crossed)
    x0, y0, w = 61, 76, 9
    for i in range(3): a.add_patch(Rectangle((x0 + (i - .5) * w + 4.5 - w / 2, y0), w, 9, fc="w", ec="k", lw=1.2, zorder=3))
    c = [x0 + (i - .5) * w + 4.5 for i in range(3)]
    arrow(c[0] - 2, y0, c[0] - 2, y0 + 9, zorder=5); arrow(c[0] + 2, y0 + 9, c[0] + 2, y0, zorder=5)
    for dx in (-2, 2):
        for yy, s in ((y0, 1), (y0 + 9, -1)): a.plot([c[1] + dx] * 2, [yy, yy + s * 2.4], "k", lw=1, zorder=5); a.plot([c[1] + dx - 1, c[1] + dx + 1], [yy + s * 2.4] * 2, "k", lw=1, zorder=5)
    arrow(c[2] - 2, y0, c[2] + 2, y0 + 9, zorder=5); arrow(c[2] - 2, y0 + 9, c[2] + 2, y0, zorder=5)
    lx, rx = c[0] - w / 2, c[2] + w / 2
    for x in (lx - 5, rx): a.add_patch(Rectangle((x, y0 + 2.5), 5, 4, fc="w", ec="k", lw=1.1)); arrow(x + .6, y0 + 1.6, x + 4.4, y0 + 7.4)
    L((lx - .0, y0 - .9), (rx, y0 - .9), lw=.8); L((lx, y0 + 9.9), (rx, y0 + 9.9), lw=.8); T(rx + 6, y0 + 4.5, "PV1\nproportional 4/3", ha="left", fontsize=7)
    return fig, a, L, T, tag, sig, tank, filt, meter, arrow, c, y0


def finish_circuit():
    fig, a, L, T, tag, sig, tank, filt, meter, arrow, c, y0 = circuit()
    pp, tt = c[1] - 2, c[1] + 2        # P/A and T/B ports of the centre position
    for ln in list(a.lines):           # move the supply riser exactly under port P
        x, y = ln.get_data()
        if len(x) == 2 and list(x) == [70, 70] and list(y) == [60, 76]: ln.set_data([70, 70, pp, pp], [60, 74, 74, 76])
    L((tt, 76), (tt, 73.2), (88, 73.2), (88, 20.5)); filt(88, 32); L((88, 28.5), (88, 5.2)); T(83, 32, "Return\nfilter", ha="right", fontsize=7); tag(95, 50, "P4"); sig((88, 50), (92.3, 50)); a.plot([88], [50], "ko", ms=3)
    tag(48, 5.2, "T1") if False else tag(16 - 3, 5.1, "T1")
    # cylinder
    cx0, cx1, yb, yt = 40, 74, 100, 110; a.add_patch(Rectangle((cx0, yb), cx1 - cx0, yt - yb, fc="w", ec="k", lw=1.3)); a.add_patch(Rectangle((55, yb), 2.6, 10, fc="k")); a.add_patch(Rectangle((57.6, 103.6), 26, 2.8, fc="w", ec="k", lw=1.2))
    a.add_patch(Rectangle((83.6, 101), 7, 8, fc="#EEEEEE", ec="k", lw=1.2)); T(87.1, 105, "Load", fontsize=7); tag(96, 105, "L1"); sig((90.6, 105), (93.3, 105)); T(57, 113, "Cylinder 80/45 mm × 300 mm", fontsize=7.5)
    L((pp, 85), (pp, 91), (43, 91), (43, 100)); L((tt, 85), (tt, 94), (71, 94), (71, 100)); tag(34, 95, "P3A"); sig((43, 95), (36.7, 95)); tag(80, 97, "P3B"); sig((71, 97), (77.3, 97)); [a.plot([x], [y], "ko", ms=3) for x, y in ((43, 95), (71, 97))]
    a.plot([3, 8], [112, 112], **K); T(9.5, 112, "Hydraulic line", ha="left", fontsize=7); sig((3, 108.5), (8, 108.5)); T(9.5, 108.5, "Sensor signal", ha="left", fontsize=7); a.plot([3, 8], [105, 105], "k--", lw=.8); T(9.5, 105, "Pilot line", ha="left", fontsize=7)
    save(fig, "F02_hydraulic_circuit")


def architecture():
    fig = plt.figure(figsize=(7.09, 4.3)); a = fig.add_axes([0, 0, 1, 1]); a.set_xlim(0, 100); a.set_ylim(0, 62); a.axis("off")
    def box(x, y, w, h, s, fc): a.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec="k", lw=1)); a.text(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=7)
    def ar(*p, s=None, xy=None, c="k", ha="center"):
        a.plot(*zip(*p), color=c, lw=1.1); a.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", lw=1.1, color=c, shrinkA=0, shrinkB=0, mutation_scale=9))
        if s: a.text(*xy, s, fontsize=6.5, ha=ha, va="center", color=c)
    AI, PL, PH = "#FCE9D4", "#DCEBF7", "#E2F2E9"
    box(4, 46, 22, 10, "Optimization layer (offline)\nGA on the plant model", AI); box(35, 46, 22, 10, "AI layer (edge computer)\nDemand forecaster,\n0.10 s horizon", AI); box(66, 46, 31, 10, "Hydraulic line, valve and cylinder\nP1–P4, F1–F2, T1, N1, M1, L1", PH)
    box(4, 25, 22, 12, "S2 feedforward\nfrom measured demand", PL); box(35, 25, 22, 12, "PLC supervisor\nrange, freshness, rate\nand plausibility checks", PL); box(66, 25, 12, 12, "PI trim\nand speed\nlimits", PL); box(86, 25, 11, 12, "VFD, motor\nand pump", PH)
    ar((26, 51), (35, 51), s="settings", xy=(30.3, 52.7)); ar((46, 46), (46, 37), s="proposed speed,\ntime stamp", xy=(47, 41.6), ha="left"); ar((26, 31), (35, 31), s="fallback", xy=(30.3, 32.7)); ar((57, 31), (66, 31), s="accepted", xy=(61.3, 32.7)); ar((78, 31), (86, 31), s="speed", xy=(81.8, 32.7))
    ar((91.5, 37), (91.5, 46)); ar((72, 46), (72, 37), s="pressure P1", xy=(73, 41.6), ha="left"); ar((66, 51), (57, 51), s="demand", xy=(61.7, 52.7)); ar((61.5, 51), (61.5, 59.5), (1.5, 59.5), (1.5, 31), (4, 31))
    a.add_patch(Rectangle((4, 3), 93, 13, fc="#FBE9E7", ec="#B3261E", lw=1.2, ls="--")); a.text(50.5, 9.5, "Hardwired protection, independent of the PLC program and the AI computer\nRV1 safety relief (170 bar); emergency stop through safety relay; safe torque off;\novercurrent, overtemperature, low-level and pressure interlocks", ha="center", va="center", fontsize=7)
    ar((91.5, 16), (91.5, 25), c="#B3261E", s="trips drive", xy=(90.3, 20.5), ha="right"); save(fig, "F04_supervisory_architecture")


def run(): style(); finish_circuit(); architecture()


if __name__ == "__main__": run()
