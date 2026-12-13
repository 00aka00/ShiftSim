"""Figures 3-7 of the paper, computed from the stored predictions and result files.

    fig3_accuracy_gain      (double column) accuracy gain over ERM with 95% CI, every method family and task
    fig4_genaug_tuning      source self-check vs target effect of GenAug for each stretch range s
    fig5_single_simulators  each simulator alone vs ShiftSim of its set (seeds 8-10)
    fig6_spectral_distance  (a) spectral distance to the real target windows, (b) distance vs accuracy of singles
    fig7_envelope_spectra   envelope spectra, HUST 20C inner race severe: real target vs source, h8 and GenAug
Each figure is written as .pdf and .png. figures/paper_numbers.csv lists every plotted mean gain with its CI
half-width, so the paper can be checked against the files.

Style: IEEE column widths (3.5 in / 7.16 in), Times, 8 pt labels and 7 pt ticks, Okabe-Ito colors (readable with
color-vision deficiency) with marker shape as a second cue (circle / diamond / square).
Internal arm names: ShiftSim = mix* (mix of the four simulators of a set), GenAug = g2 / g2generic,
GenAug-tuned = g2t, TSM-mix = hmix (phase vocoder / WSOLA / LPC), Resample = g1 / g1naive.

Usage:
    python scripts/make_figures.py

Reads:  results/predictions/, results/genaug_tuned_selection_{task}.json, results/spectral_fidelity.json;
        Fig. 7 also SHIFTSIM_DATA/hust/ and simulators/20C_h8/
Writes: figures/fig3_* ... fig7_* (.pdf, .png), figures/paper_numbers.csv
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.serif": ["Times New Roman", "Times"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 0.9, "savefig.dpi": 600})

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "results" / "predictions"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
BLUE, GREEN, VERM, INK, GREY, LIGHT = "#0072B2", "#009E73", "#D55E00", "#222222", "#8c8c8c", "#e3e3e3"
NTEST = {"5C": 2400, "7C": 2400, "17C": 1800, "20C": 1800}
TASKS = ["5C", "7C", "17C", "20C"]
TITLE = {"5C": "PU 5C: 1500 → 900 r/min", "7C": "PU 7C: 1000 → 400 N",
         "17C": "HUST 17C: 65–75 → 80 Hz", "20C": "HUST 20C: 70–80 → 65 Hz"}
SHORT = {"5C": "PU 5C", "7C": "PU 7C", "17C": "HUST\n17C", "20C": "HUST\n20C"}
MIXES = {"5C": ["mix1234", "mixB", "mixC", "mixD"], "7C": ["mix1234", "mixB", "mixC"], "17C": ["mix"], "20C": ["mix"]}
COMBOS = {"5C": ["combo"], "7C": ["combo", "comboB", "comboC"], "17C": ["combo"], "20C": ["combo"]}
NAME = {t: dict(g1="g1naive", g2="g2generic") for t in ("5C", "7C")} | {t: dict(g1="g1", g2="g2") for t in ("17C", "20C")}
BESTDG = {"5C": "dcoral", "7C": "dgnis", "17C": "cnnc", "20C": "cnnc"}          # published best (dg_rerun.md)
SINGLES = {"5C": [f"c{i}" for i in range(1, 17)], "7C": [f"c{i}" for i in range(1, 14) if i != 7],
           "17C": ["h2", "h3", "h4", "h9"], "20C": ["h5", "h6", "h7", "h8"]}
SETS = {"5C": {"A": ["c1", "c2", "c3", "c4"], "B": ["c5", "c6", "c7", "c8"], "C": ["c9", "c10", "c11", "c12"], "D": ["c13", "c14", "c15", "c16"]},
        "7C": {"A": ["c1", "c2", "c3", "c4"], "B": ["c5", "c6", "c13", "c8"], "C": ["c9", "c10", "c11", "c12"]},
        "17C": {"": ["h2", "h3", "h4", "h9"]}, "20C": {"": ["h5", "h6", "h7", "h8"]}}
ROWS_LOG = []


def acc(t, n, seeds=range(8, 16)):
    """Target accuracy (%) of arm n on task t, one value per seed."""
    y = np.arange(NTEST[t]) // (NTEST[t] // (12 if t in ("5C", "7C") else 9))
    fs = [P / f"{t}_{n}_s{s}.npz" for s in seeds]
    if not all(f.exists() for f in fs):
        raise FileNotFoundError(f"{t} {n}")
    return 100 * np.array([(np.load(f)["test"].astype(np.float32).argmax(1) == y).mean() for f in fs])


def gain_ci(t, v, e):
    """Mean gain and 95% CI half-width: paired over seeds on HUST (bit-reproducible training), Welch on PU (seeds
    not paired, since PU training was not deterministic)."""
    if t in ("17C", "20C"):
        d = v - e
        return d.mean(), stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    a2, b2 = v.var(ddof=1) / len(v), e.var(ddof=1) / len(e)
    df = (a2 + b2) ** 2 / (a2 ** 2 / (len(v) - 1) + b2 ** 2 / (len(e) - 1))
    return v.mean() - e.mean(), stats.t.ppf(0.975, df) * np.sqrt(a2 + b2)


def clean(ax, left=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)


def fig_gain():
    """Fig. 3: accuracy gain over ERM with 95% CI for every method family and task."""
    # (label, color, marker, arms per task as a function of t)
    rows = [("ShiftSim ($K$=4)", BLUE, "o", lambda t: MIXES[t]),
            ("ShiftSim + GenAug", BLUE, "o", lambda t: COMBOS[t]),
            ("DG + ShiftSim", BLUE, "o", lambda t: [BESTDG[t] + "_mix"]),
            ("DG, best of three", GREEN, "D", lambda t: ["BESTDG"]),
            ("GenAug-tuned", VERM, "s", lambda t: ["g2t"]),
            ("GenAug", VERM, "s", lambda t: [NAME[t]["g2"]]),
            ("TSM-mix", VERM, "s", lambda t: ["hmix"]),
            ("Resample", VERM, "s", lambda t: [NAME[t]["g1"]])]
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 1.85), sharey=True, sharex=True)
    for ax, t in zip(axs, TASKS):
        e = acc(t, "erm")
        for k, (lab, col, mk, arms) in enumerate(rows):
            names = arms(t)
            vals = []
            for n in names:
                if n == "BESTDG":
                    dg = {m: acc(t, m) for m in ("dcoral", "cnnc", "dgnis")}
                    n = max(dg, key=lambda m: dg[m].mean())
                if n == "g2t" and t in ("7C", "17C"):
                    vals.append((n, None)); continue
                vals.append((n, acc(t, n)))
            m = len(vals)
            for j, (n, v) in enumerate(vals):
                y = k + (j - (m - 1) / 2) * (0.2 if m > 2 else 0.17)
                if v is None:                                   # GenAug-tuned selected no augmentation: identical to ERM
                    ax.scatter([0], [y], s=14, marker="x", color=col, linewidth=0.9, zorder=3)
                    ax.text(3.0, y, "none selected", fontsize=5.5, va="center", color=GREY)
                    ROWS_LOG.append((t, lab, n, 0.0, 0.0)); continue
                d, h = gain_ci(t, v, e)
                ROWS_LOG.append((t, lab, n, d, h))
                ax.plot([d - h, d + h], [y, y], color=col, lw=0.8, solid_capstyle="butt", zorder=2)
                ax.scatter([d], [y], s=13 if mk != "D" else 11, marker=mk, zorder=3, linewidth=0.7,
                           facecolor=col, edgecolor="white")
        for b in (2.5, 3.5):
            ax.axhline(b, color=LIGHT, lw=0.6, zorder=0)
        ax.axvline(0, color=INK, lw=0.7, zorder=1)
        ax.set_xlim(-45, 45); ax.set_xticks([-40, -20, 0, 20, 40])
        ax.grid(axis="x", color=LIGHT, lw=0.5); ax.set_axisbelow(True)
        ax.set_title(TITLE[t], pad=3)
        clean(ax, left=t == "5C")
    axs[0].set_yticks(range(len(rows))); axs[0].set_yticklabels([r[0] for r in rows]); axs[0].set_ylim(len(rows) - 0.5, -0.6)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=BLUE, marker="o", ls="", ms=3.5, markeredgecolor="white", label="uses ShiftSim copies"),
          Line2D([], [], color=GREEN, marker="D", ls="", ms=3, markeredgecolor="white", label="DG method"),
          Line2D([], [], color=VERM, marker="s", ls="", ms=3.3, markeredgecolor="white", label="no LLM"),
          Line2D([], [], color=GREY, lw=0.8, label="95% CI")]
    fig.legend(handles=hs, loc="upper center", ncol=4, frameon=False, fontsize=7, handlelength=1.3, columnspacing=1.2,
               handletextpad=0.4, bbox_to_anchor=(0.6, 1.0))
    fig.tight_layout(rect=(0, 0.06, 1, 0.9), w_pad=0.6, pad=0.4)
    fig.text(0.6, 0.012, "Accuracy gain over ERM (percentage points), mean over seeds 8–15", ha="center", fontsize=8)
    fig.savefig(OUT / "fig3_accuracy_gain.pdf"); fig.savefig(OUT / "fig3_accuracy_gain.png", dpi=250); plt.close(fig)


def fig_singles():
    """Fig. 5: each simulator alone (dots) and ShiftSim of its set (bars), ERM as a dashed line; seeds 8-10."""
    fig, ax = plt.subplots(figsize=(3.5, 1.6))
    x, ticks, labels, seps = 0, [], [], []
    for t in TASKS:
        e = acc(t, "erm", (8, 9, 10)).mean(); x0 = x
        for st, cs in SETS[t].items():
            v = [acc(t, c, (8, 9, 10)).mean() for c in cs]
            mixn = MIXES[t][list(SETS[t]).index(st)]
            mv = acc(t, mixn, (8, 9, 10)).mean()
            ax.scatter(x + np.linspace(-0.15, 0.15, len(v)), v, s=9, color=BLUE, edgecolor="white", linewidth=0.4, zorder=5)
            ax.plot([x - 0.32, x + 0.32], [mv, mv], color=INK, lw=1.4, solid_capstyle="butt", zorder=4)
            ticks.append(x); labels.append(st if st else "")
            x += 1
        ax.plot([x0 - 0.45, x - 0.55], [e, e], color=VERM, lw=0.9, ls=(0, (3, 1.5)), zorder=2)
        ax.text((x0 + x - 1) / 2, -0.15, SHORT[t], ha="center", va="top", fontsize=7, transform=ax.get_xaxis_transform())
        seps.append(x - 0.5); x += 0.0
    for s in seps[:-1]:
        ax.axvline(s, color=LIGHT, lw=0.6, zorder=0)
    ax.set_xticks(ticks); ax.set_xticklabels(labels); ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_xlim(-0.6, x - 0.4); ax.set_ylim(17, 100); ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_ylabel("Target accuracy (%)")
    ax.grid(axis="y", color=LIGHT, lw=0.5); ax.set_axisbelow(True); clean(ax)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", ls="", ms=3.5, color=BLUE, markeredgecolor="white", label="single simulator"),
          Line2D([], [], color=INK, lw=1.4, label="ShiftSim (mix of the set)"),
          Line2D([], [], color=VERM, lw=0.9, ls=(0, (3, 1.5)), label="ERM")]
    ax.legend(handles=hs, loc="lower right", ncol=3, frameon=False, handlelength=1.4, columnspacing=0.9,
              handletextpad=0.4, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)
    fig.tight_layout(pad=0.2); fig.subplots_adjust(bottom=0.22)
    fig.savefig(OUT / "fig5_single_simulators.pdf"); fig.savefig(OUT / "fig5_single_simulators.png", dpi=250); plt.close(fig)


def _load(name, file):
    s = importlib.util.spec_from_file_location(name, ROOT / file)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def env(X, fs, lo, hi):
    b, a = signal.butter(4, 1000, "highpass", fs=fs)
    e = np.abs(signal.hilbert(signal.filtfilt(b, a, X, axis=1), axis=1)); e -= e.mean(1, keepdims=True)
    S = np.abs(np.fft.rfft(e * np.hanning(X.shape[1]), axis=1)).mean(0); f = np.fft.rfftfreq(X.shape[1], 1 / fs)
    k = (f >= lo) & (f <= hi)
    return f[k], S[k] / S[k].max()


def fig_fid():
    """Fig. 7: envelope spectra on HUST 20C, inner race severe: real target vs source, simulator h8 and GenAug."""
    g96 = _load("g96", "scripts/spectral_fidelity.py")
    t, cls, src = "20C", 2, 70                                   # inner race, severe; source 70 Hz -> target 65 Hz
    R = g96.rig(t); C = R["cond"]
    rows = slice(cls * 50, (cls + 1) * 50)
    Xs, Xt = g96.sub(src, R)[rows], g96.sub(R["tgt"], R)[rows]
    sim = R["chk"].shift_module(g96.OUT / f"{t}_h8" / "shift.py")
    lo, hi = 250, 800
    real = env(Xt, R["fs"], lo, hi)
    comps = [("source, 70 Hz", Xs, GREY), ("simulator h8, 70 → 65 Hz", R["chk"].apply(sim, Xs, C[src], C[65], 0), BLUE),
             ("GenAug", R["gen"](Xs, 1001), VERM)]
    # BPFI = 5.43 f_r for set frequency hz; shaft speed 59.4 x hz r/min
    bp = lambda hz: 5.43 * 59.4 * hz / 60
    fig, axs = plt.subplots(3, 1, figsize=(3.5, 2.65), sharex=True, sharey=True)
    for i, (ax, (lab, X, col)) in enumerate(zip(axs, comps)):
        for h in (1, 2):
            ax.axvline(h * bp(65), color=INK, lw=0.6, ls="-", zorder=1, alpha=0.55)
            ax.axvline(h * bp(70), color=GREY, lw=0.6, ls=(0, (1.5, 1.5)), zorder=1)
        ax.plot(*real, color=INK, lw=0.9, zorder=3)
        f, S = env(X, R["fs"], lo, hi)
        ax.plot(f, S, color=col, lw=0.9, zorder=4, alpha=0.95)
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], color=INK, lw=0.9, label="real, 65 Hz (target)"), Line2D([], [], color=col, lw=0.9, label=lab)]
        lg = ax.legend(handles=hs, loc="upper right", ncol=2, fontsize=6.5, handlelength=1.3, columnspacing=0.8,
                       handletextpad=0.4, borderaxespad=0.1, borderpad=0.25, frameon=True, fancybox=False)
        lg.get_frame().set_linewidth(0); lg.get_frame().set_facecolor("white"); lg.get_frame().set_alpha(1.0)
        lg.set_zorder(6)
        ax.text(0.01, 0.95, f"({'abc'[i]})", transform=ax.transAxes, ha="left", va="top", fontsize=7)
        ax.set_ylim(0, 1.42); ax.set_yticks([0, 0.5, 1]); clean(ax)
    axs[0].text(bp(65) - 3, 1.44, "BPFI at 65 Hz", ha="right", va="bottom", fontsize=6.5, color=INK)
    axs[0].text(bp(70) + 3, 1.44, "70 Hz", ha="left", va="bottom", fontsize=6.5, color=GREY)
    axs[0].text(2 * bp(65) - 3, 1.44, "2×BPFI at 65 Hz", ha="right", va="bottom", fontsize=6.5, color=INK)
    axs[0].text(2 * bp(70) + 3, 1.44, "70 Hz", ha="left", va="bottom", fontsize=6.5, color=GREY)
    axs[1].set_ylabel("Normalized envelope spectrum")
    axs[-1].set_xlabel("Envelope frequency (Hz)"); axs[-1].set_xlim(lo, hi)
    fig.tight_layout(pad=0.2, h_pad=0.3)
    fig.savefig(OUT / "fig7_envelope_spectra.pdf"); fig.savefig(OUT / "fig7_envelope_spectra.png", dpi=250); plt.close(fig)


def fig_tuning():
    """Fig. 4: source self-check (LOSO, held-out source accuracy) vs the effect on the target, both as change
    from no augmentation.

    Source side: results/genaug_tuned_selection_{task}.json (1500 iterations, seed 1). Target: GenAug with stretch
    range s on seeds 8-15 (s = 1.67 is the untuned GenAug arm; the selected s on 5C and 20C is the GenAug-tuned
    arm); 'none' is ERM.
    """
    import json
    cands = ["none", "1.05", "1.15", "1.35", "1.667"]
    labs = ["0", "5", "15", "35", "67"]                   # s - 1 in percent; 0 = no augmentation
    fig, axs = plt.subplots(1, 4, figsize=(3.5, 1.55), sharey=True)
    for ax, t in zip(axs, TASKS):
        d = json.load(open(ROOT / "results" / f"genaug_tuned_selection_{t}.json"))
        sc = d["_scores"]; ch = d["_choice"]
        src = [100 * (sc[c] - sc["none"]) for c in cands]
        e = acc(t, "erm").mean()
        tg = {"1.667": acc(t, NAME[t]["g2"]).mean() - e}
        if ch != "none":
            tg[ch] = acc(t, "g2t").mean() - e
        ax.axhline(0, color=INK, lw=0.5, zorder=1)
        # ring with a white face under the selected point, so the zero line does not cross it
        ax.scatter([cands.index(ch)], [src[cands.index(ch)]], s=46, facecolor="white", edgecolor=INK, linewidth=0.7,
                   zorder=1.5, clip_on=False)
        ax.plot(range(5), src, color=GREY, ls="", marker="o", ms=3, zorder=2)   # five separate candidates: no line
        xs = [cands.index(c) for c in tg]; ys = list(tg.values())
        ax.scatter(xs, ys, s=16, marker="s", color=VERM, edgecolor="white", linewidth=0.5, zorder=4)
        ax.set_xlim(-0.5, 4.5)
        ax.set_xticks(range(5)); ax.set_xticklabels(labs, fontsize=6); ax.tick_params(axis="x", pad=1.5)
        ax.set_title(SHORT[t].replace("\n", " "), fontsize=7, pad=2)
        ax.set_ylim(-40, 25); ax.set_yticks([-40, -20, 0, 20])
        ax.grid(axis="y", color=LIGHT, lw=0.5); ax.set_axisbelow(True); clean(ax)
        if t != "5C":
            ax.tick_params(axis="y", labelleft=False)
    axs[0].set_ylabel("Change (points)", fontsize=7)
    fig.text(0.56, 0.005, "Candidate setting: maximum stretch $s-1$ (%)", ha="center", va="bottom", fontsize=7)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=GREY, ls="", marker="o", ms=3, label="held-out source (check)"),
          Line2D([], [], color=VERM, ls="", marker="s", ms=3.5, markeredgecolor="white", label="target"),
          Line2D([], [], color=INK, ls="", marker="o", ms=5, markerfacecolor="none", markeredgewidth=0.7, label="selected")]
    fig.legend(handles=hs, loc="upper center", ncol=3, fontsize=6.5, frameon=False, handlelength=1.4, columnspacing=0.9,
               handletextpad=0.4, bbox_to_anchor=(0.56, 1.02))
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0, 0.07, 1, 0.9))
    fig.savefig(OUT / "fig4_genaug_tuning.pdf"); fig.savefig(OUT / "fig4_genaug_tuning.png", dpi=250); plt.close(fig)


def fig_spec():
    """Fig. 6: (a) spectral distance to the real target windows per task and method; (b) single simulators,
    distance vs accuracy, both centered on the task mean. Data: results/spectral_fidelity.json."""
    import json
    F = json.load(open(ROOT / "results" / "spectral_fidelity.json"))
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.6), gridspec_kw=dict(width_ratios=[1.15, 1]))
    for i, t in enumerate(TASKS):
        base, mix = F[t]["base"], F[t]["mix"]
        # left to right: Resample, TSM-mix, ShiftSim sets, GenAug, so that no marker hides another
        a.plot([i - 0.4, i + 0.4], [base["none"]] * 2, color=INK, lw=1.2, zorder=3)
        a.scatter([i - 0.33], [base["G1"]], marker="s", s=12, color=VERM, edgecolor="white", linewidth=0.4, zorder=4)
        a.scatter([i - 0.2], [base["HMIX"]], marker="^", s=14, color=VERM, edgecolor="white", linewidth=0.4, zorder=4)
        a.scatter([i + 0.33], [base["G2"]], marker="D", s=10, color=VERM, edgecolor="white", linewidth=0.4, zorder=4)
        mv = list(mix.values())
        a.scatter(i + np.linspace(-0.07, 0.19, len(mv)) if len(mv) > 1 else [i + 0.06], mv, marker="o", s=12,
                  color=BLUE, edgecolor="white", linewidth=0.4, zorder=5)
    a.set_yscale("log"); a.set_yticks([1, 2, 5, 10, 20]); a.set_yticklabels(["1", "2", "5", "10", "20"])
    a.minorticks_off(); a.set_ylim(0.9, 24)
    a.set_xticks(range(4)); a.set_xticklabels(["5C", "7C", "17C", "20C"], fontsize=6.5)
    a.set_ylabel("Distance to real target (dB)", fontsize=7); a.grid(axis="y", color=LIGHT, lw=0.5); a.set_axisbelow(True)
    clean(a); a.text(0.02, 0.98, "(a)", transform=a.transAxes, va="top", fontsize=7)
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=INK, lw=1.2, label="unchanged"), Line2D([], [], color=BLUE, ls="", marker="o", ms=3, label="ShiftSim"),
          Line2D([], [], color=VERM, ls="", marker="s", ms=3, label="Resample"), Line2D([], [], color=VERM, ls="", marker="^", ms=3.4, label="TSM-mix"),
          Line2D([], [], color=VERM, ls="", marker="D", ms=2.6, label="GenAug")]
    fig.legend(handles=hs, loc="upper center", ncol=5, fontsize=6.3, frameon=False, handlelength=1.1, columnspacing=0.7,
               handletextpad=0.3, bbox_to_anchor=(0.5, 1.01))
    mk = {"5C": "o", "7C": "s", "17C": "^", "20C": "D"}
    xs, ys = [], []
    for t in TASKS:
        sg, ac = F[t]["single"], F[t]["acc"]
        cs = [c for c in sg if ac.get(c) is not None]
        d = np.array([sg[c] for c in cs]); y = np.array([ac[c] for c in cs])
        d, y = d - d.mean(), y - y.mean()
        xs += list(d); ys += list(y)
        wk = np.array([t == "5C" and c in ("c1", "c2", "c3", "c4") for c in cs])
        b.scatter(d[~wk], y[~wk], marker="o", s=10, color=BLUE, edgecolor="white", linewidth=0.4, zorder=3)
        if wk.any():
            b.scatter(d[wk], y[wk], marker="o", s=10, facecolor="white", edgecolor=BLUE, linewidth=0.7, zorder=3)
    k = np.polyfit(xs, ys, 1); xx = np.array([min(xs), max(xs)])
    b.plot(xx, np.polyval(k, xx), color=GREY, lw=0.8, ls=(0, (3, 1.5)), zorder=2)
    b.axhline(0, color=LIGHT, lw=0.5, zorder=1); b.axvline(0, color=LIGHT, lw=0.5, zorder=1); b.set_ylim(-37, 29)
    b.set_xlabel("Distance, centered (dB)", fontsize=7); b.set_ylabel("Accuracy, centered (points)", fontsize=7)
    b.text(0.03, 0.03, "$\\rho=-0.51$ (all 36)\n$\\rho=-0.36$ (without\n5C set A, hollow)", transform=b.transAxes,
           ha="left", va="bottom", fontsize=6, linespacing=1.1)
    b.text(0.02, 0.98, "(b)", transform=b.transAxes, va="top", fontsize=7)
    clean(b)
    fig.tight_layout(pad=0.2, w_pad=0.8, rect=(0, 0, 1, 0.9))
    fig.savefig(OUT / "fig6_spectral_distance.pdf"); fig.savefig(OUT / "fig6_spectral_distance.png", dpi=250); plt.close(fig)


if __name__ == "__main__":
    fig_gain(); fig_singles(); fig_fid(); fig_tuning(); fig_spec()
    with open(OUT / "paper_numbers.csv", "w", encoding="utf-8") as f:
        f.write("task,row,arm,gain_vs_erm,ci95_half\n" + "".join(f"{t},{r},{n},{d:.2f},{h:.2f}\n" for t, r, n, d, h in ROWS_LOG))
    print("ok", len(ROWS_LOG))
