"""Figures and LaTeX tables of the paper (called by analyze.py).
"""
import math
import os
import statistics as st
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

C_LDP, C_HADP, C_GREY, C_BASE = "#1f3b73", "#c0001a", "#6b6b6b", "#7a7a7a"
PANEL = (2.08, 1.80)         # one of three panels of a full-width IEEE figure (printed at 0.32 x 7.16 in)
FS_BASE, FS_SMALL = 8, 7     # axis labels; legend and ticks (smallest text 7 pt at print size)


def _style():
    plt.rcParams.update({
        "font.size": FS_BASE, "axes.labelsize": FS_BASE, "axes.titlesize": FS_SMALL, "legend.fontsize": FS_SMALL,
        "xtick.labelsize": FS_SMALL, "ytick.labelsize": FS_SMALL, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.4, "grid.linestyle": "-", "lines.linewidth": 1.1,
        "lines.markersize": 3.2, "legend.frameon": False, "legend.handlelength": 1.8, "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.25, "xtick.direction": "out", "ytick.direction": "out", "figure.dpi": 150,
        "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.titlelocation": "left", "errorbar.capsize": 1.5})


def _save(fig, figdir, name, saver=None):
    if saver is not None:            # hook used by checks; default: pdf + png
        saver(fig, figdir, name)
        return
    for ext in ("pdf", "png"):            # no creation date in the PDF, so that reruns give identical files
        fig.savefig(os.path.join(figdir, f"{name}.{ext}"), **({"metadata": {"CreationDate": None}} if ext == "pdf" else {}))
    plt.close(fig)


def _legend_above(ax, ncol=2, x0=-0.30, **kw):
    """Legend outside the axes, above it."""
    return ax.legend(loc="lower left", bbox_to_anchor=(x0, 1.01), ncol=ncol, fontsize=FS_SMALL, handlelength=1.3,
                     handletextpad=0.4, columnspacing=0.7, borderaxespad=0.0, alignment="left", **kw)


def _logy(ax, dense=None):
    """Log y axis with plain labels: decades only, or 1-2-5 when the range is short."""
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    if dense is None:
        dense = math.log10(hi / lo) < 1.6
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0) if dense else (1.0,)))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=tuple(range(2, 10))))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _log2x(ax, ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns])
    ax.xaxis.set_minor_locator(NullLocator())


_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201,
         12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.060,
         30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980}


def _ci(v):
    """Half-width of the 95% t confidence interval of the mean (same table as analyze.py)."""
    v = [float(x) for x in v]
    if len(v) < 2:
        return 0.0
    df = len(v) - 1
    t = next((_T975[k] for k in sorted(_T975) if df <= k), 1.96)
    return t * st.stdev(v) / math.sqrt(len(v))


def _q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(math.ceil(p * len(v))) - 1))]


# Fig. 2
def fig_feasibility(res, figdir, read, notes, saver=None):
    """Local KLMM decryption (model and measured) vs. L-DP LocalRetrieve."""
    micro, proto, retr = read(os.path.join(res, "micro.csv")), read(os.path.join(res, "proto.csv")), read(os.path.join(res, "retrieve.csv"))
    if not (micro and proto and retr):
        return
    import numpy as np
    P = st.mean(float(r["ms"]) for r in micro if r["op"] == "P")
    bsgs = st.mean(float(r["ms_bsgs"]) for r in retr if r["mode"] == "embedding")
    lr, base = defaultdict(list), defaultdict(list)
    for r in proto:
        if r["protocol"] == "L-DP" and r["variant"] == "naive":
            if r["algo"] == "LocalRetrieve":
                lr[int(r["n"])].append(float(r["ms"]))
            elif r["algo"] == "BaselineLocalDecrypt":
                base[int(r["n"])].append(float(r["ms"]))
    lr_all = [x for v in lr.values() for x in v]
    model = lambda n: (n + 1) * P + bsgs
    n100 = next(n for n in range(1, 1000) if model(n) > 100)
    n300 = next(n for n in range(1, 1000) if model(n) > 300)
    fig, ax = plt.subplots(figsize=(3.35, 2.15))
    ax.set_xscale("function", functions=(np.sqrt, np.square))
    xs = np.linspace(1, 100, 400)
    ax.axhspan(0, 100, color="#2a9d8f", alpha=0.08, lw=0)
    ax.axhspan(100, 300, color="#f4a300", alpha=0.09, lw=0)
    ax.axhspan(300, 1300, color=C_HADP, alpha=0.05, lw=0)
    h1, = ax.plot(xs, [model(x) for x in xs], color=C_HADP, lw=1.6, label="Local KLMM decryption, model")
    mn = sorted(n for n in base if n <= 100)
    h2 = ax.errorbar(mn, [st.mean(base[n]) for n in mn], yerr=[_ci(base[n]) for n in mn], fmt="o", color=C_HADP, mfc="white",
                     ms=3.6, lw=0.8, label="Local KLMM decryption, measured")
    h3, = ax.plot([1, 100], [st.mean(lr_all)] * 2, color=C_LDP, lw=1.6, label="L-DP LocalRetrieve, measured")
    ax.axhline(100, color="black", lw=0.7, ls="--")
    ax.text(99, 114, "V2X latency requirement, 100 ms", ha="right", va="bottom", fontsize=FS_SMALL)
    ax.axhline(300, color="black", lw=0.7, ls="--")
    ax.text(1.08, 314, "assumed wearable\nbudget, 300 ms", ha="left", va="bottom", fontsize=FS_SMALL, linespacing=1.05)
    for n0, (tx, ty) in ((n100, (n100 + 0.7, 62)), (n300, (n300 + 1.6, 252))):
        ax.plot([n0], [model(n0)], "o", color="black", ms=3.6, zorder=5)
        ax.text(tx, ty, f"$n\\geq{n0}$", ha="left", va="center", fontsize=FS_SMALL)
    ax.set_xlim(1, 100)
    ax.set_ylim(0, 1300)
    ax.set_xticks([1, 5, 10, 20, 40, 60, 80, 100])
    ax.set_xlabel("Vector dimension $n$")
    ax.set_ylabel("EC computation (ms)")
    ax.grid(False)
    ax.legend(handles=[h1, h2, h3], loc="upper left", fontsize=FS_SMALL, handlelength=1.6, borderpad=0.35,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    _save(fig, figdir, "fig_feasibility", saver)
    notes.append(f"Fig. feasibility: P = {P:.2f} ms, BSGS = {bsgs:.2f} ms; KLMM local decryption exceeds 100 ms for n >= {n100} "
                 f"and 300 ms for n >= {n300}; LocalRetrieve {min(st.mean(v) for v in lr.values()):.2f}-{max(st.mean(v) for v in lr.values()):.2f} ms "
                 f"(mean {st.mean(lr_all):.2f}); model vs measured: " + ", ".join(f"n={n}: {model(n):.0f}/{st.mean(base[n]):.0f} ms" for n in mn))


# protocol level
def _best(par, proto, op_prefix, threads):
    """Min over the variants of an operation at a thread count, per n."""
    out = {}
    for (p, n, op, t), v in par.items():
        if p == proto and op.startswith(op_prefix) and t == threads:
            m = st.mean(v)
            if n not in out or m < out[n][0]:
                out[n] = (m, _ci(v), op)
    return out


def figs_protocol(res, figdir, read, notes, saver=None):
    proto, parr = read(os.path.join(res, "proto.csv")), read(os.path.join(res, "parallel.csv"))
    if not proto:
        return
    d = defaultdict(list)
    for r in proto:
        d[(r["protocol"], int(r["n"]), r["variant"], r["algo"])].append(float(r["ms"]))
    ns = sorted({k[1] for k in d})
    par = defaultdict(list)
    tmax = 1
    for r in parr or []:
        par[(r["protocol"], int(r["n"]), r["op"], int(r["threads"]))].append(float(r["ms"]))
        tmax = max(tmax, int(r["threads"]))
    for algo, fname, ylab in (("IssueToken", "fig_proto_issue_DP", "Token issuance, DP (ms)"),
                              ("CloudEval", "fig_proto_eval_CP", "Evaluation, CP (ms)")):
        fig, ax = plt.subplots(figsize=PANEL)
        for p, col, mk in (("L-DP", C_LDP, "o"), ("HA-DP", C_HADP, "s")):
            xs = [n for n in ns if (p, n, "naive", algo) in d]
            ax.errorbar(xs, [st.mean(d[(p, n, "naive", algo)]) for n in xs], yerr=[_ci(d[(p, n, "naive", algo)]) for n in xs],
                        color=col, marker=mk, mfc="white", ls="--", lw=1.0, label=f"{p}, 1 thr.")
            b = _best(par, p, algo, tmax)
            if b:
                xs = sorted(b)
                ax.errorbar(xs, [b[n][0] for n in xs], yerr=[b[n][1] for n in xs], color=col, marker=mk, ls="-",
                            label=f"{p}, {tmax} thr.")
                notes.append(f"{p} {algo} at {tmax} threads: " + ", ".join(f"n={n}: {b[n][0]:.1f} ms ({b[n][2]})" for n in xs))
        _logy(ax)
        _log2x(ax, ns)
        ax.set_xlabel("Vector dimension $n$")
        ax.set_ylabel(ylab)
        _legend_above(ax)
        _save(fig, figdir, fname, saver)
    # (c) LocalRetrieve, stacked G_T exponentiation + BSGS
    fig, ax = plt.subplots(figsize=PANEL)
    w = 0.38
    for i, (p, col) in enumerate((("L-DP", C_LDP), ("HA-DP", C_HADP))):
        e1 = [st.mean(d[(p, n, "naive", "LocalRetrieve_GTexp")]) for n in ns]
        e2 = [st.mean(d[(p, n, "naive", "LocalRetrieve_BSGS")]) for n in ns]
        tot = [d[(p, n, "naive", "LocalRetrieve")] for n in ns]
        xs = [j + (i - 0.5) * w for j in range(len(ns))]
        ax.bar(xs, e1, w, color=col, label=f"{p}: $\\mathbb{{G}}_T$ exp.")
        ax.bar(xs, e2, w, bottom=e1, color=col, alpha=0.35, hatch="////", edgecolor=col, lw=0.3, label=f"{p}: BSGS")
        ax.errorbar(xs, [st.mean(t) for t in tot], yerr=[_ci(t) for t in tot], fmt="none", ecolor="black", lw=0.7)
    ax.set_yticks([0, 5, 10])
    ax.set_xticks(range(len(ns)))
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlim(-0.6, len(ns) - 0.4)
    ax.set_ylim(0, 14)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Vector dimension $n$ ($\\Delta=2^7$)")
    ax.set_ylabel("LocalRetrieve, EC (ms)")
    _legend_above(ax)
    _save(fig, figdir, "fig_proto_retrieve_EC", saver)


# application level
def figs_application(res, figdir, read, sizes, notes, args, saver=None):
    proto, S, e2e = read(os.path.join(res, "proto.csv")), sizes(res), read(os.path.join(res, "e2e.csv"))
    # (a) energy (model)
    if proto and S:
        d = defaultdict(list)
        for r in proto:
            if r["protocol"] == "L-DP" and r["variant"] == "naive":
                d[(int(r["n"]), r["algo"])].append(float(r["ms"]))
        ns = sorted({n for n, _ in d})
        Pw, tx, k = args.watts, args.tx_uj_per_bit * 1e-6, args.mcu_scale
        uplink = "blind_masked_query_u_plus_tpk" if ("L-DP", ns[0], "blind_masked_query_u_plus_tpk") in S else "query_y_plus_tpk"
        e_loc = [1e3 * (Pw * k * st.mean(d[(n, "BaselineLocalDecrypt")]) / 1e3 + tx * 8 * S[("L-DP", n, "baseline_download_ct_and_key")][0]) for n in ns]
        e_del = [1e3 * (Pw * k * st.mean(d[(n, "LocalRetrieve")]) / 1e3 + tx * 8 * (S[("L-DP", n, uplink)][0] + S[("L-DP", n, "ct_out")][0])) for n in ns]
        e_bfg = [1e3 * Pw * k * st.mean(d[(n, "BlindFactorGen")]) / 1e3 for n in ns]
        fig, ax = plt.subplots(figsize=PANEL)
        ax.plot(ns, e_loc, color=C_BASE, marker="x", ls=":", label="KLMM on device")
        ax.plot(ns, e_del, color=C_LDP, marker="o", label="L-DP, online")
        ax.plot(ns, [a + b for a, b in zip(e_del, e_bfg)], color=C_LDP, marker="o", mfc="white", ls="--",
                label="L-DP, incl. $z$ gen.")
        ax.set_yscale("log")
        ax.set_ylim(20, max(e_loc) * 2)
        _logy(ax)
        _log2x(ax, ns)
        ax.set_xlabel("Vector dimension $n$")
        ax.set_ylabel("Modeled energy (mJ)")
        _legend_above(ax)
        _save(fig, figdir, "fig_app_energy_model", saver)
        notes.append(f"Energy model ({Pw * 1e3:.0f} mW, x{k:g}, {args.tx_uj_per_bit} uJ/bit, uplink={uplink}): L-DP online "
                     f"{min(e_del):.1f}-{max(e_del):.1f} mJ (+BlindFactorGen {min(e_bfg):.1f}-{max(e_bfg):.1f} mJ if not pre-computed); "
                     f"KLMM on the device {e_loc[0]:.0f}-{e_loc[-1]:.0f} mJ; ratio {e_loc[0] / e_del[0]:.0f}x-{e_loc[-1] / e_del[-1]:.0f}x")
    # (b) traffic at the EC (exact encodings)
    if S:
        ns = sorted({k[1] for k in S if k[1] > 0})
        fig, ax = plt.subplots(figsize=PANEL)
        for p, col, mk in (("L-DP", C_LDP, "o"), ("HA-DP", C_HADP, "s")):
            base = [S[(p, n, "baseline_download_ct_and_key")][0] / 1024 for n in ns]
            up = [S[(p, n, "blind_masked_query_u_plus_tpk")][0] / 1024 for n in ns]
            down = [S[(p, n, "ct_out")][0] / 1024 for n in ns]
            ax.plot(ns, base, color=col, ls=":", marker="x", label=f"{p}, local")
            ax.plot(ns, [u + dn for u, dn in zip(up, down)], color=col, marker=mk, label=f"{p}, delegated")
        ax.plot(ns, down, color="black", lw=0.9, ls="-.")
        ax.text(ns[-1], down[-1] * 1.35, f"downlink $\\mathsf{{ct}}^{{\\mathsf{{out}}}}$: {S[('L-DP', ns[0], 'ct_out')][0]} B", ha="right", va="bottom", fontsize=FS_SMALL)
        ax.set_yscale("log")
        ax.set_ylim(0.15, 600)
        _logy(ax)
        _log2x(ax, ns)
        ax.set_xlabel("Vector dimension $n$")
        ax.set_ylabel("EC traffic per query (KiB)")
        _legend_above(ax)
        _save(fig, figdir, "fig_app_traffic", saver)
    # (c) end-to-end latency (measured)
    if e2e:
        d = defaultdict(list)
        for r in e2e:
            d[(r["protocol"], int(r["n"]), r["config"], float(r["owd_ms"]))].append(float(r["ms_e2e"]))
        cfg = "opt-maxT-blind" if any(k[2] == "opt-maxT-blind" for k in d) else "opt-maxT"
        owds = sorted({k[3] for k in d})
        fig, ax = plt.subplots(figsize=PANEL)
        for p, col, mk in (("L-DP", C_LDP, "o"), ("HA-DP", C_HADP, "s")):
            for o, ls, mf in ((owds[0], "-", col), (owds[-1], "--", "white")):
                keys = sorted((k for k in d if k[0] == p and k[2] == cfg and k[3] == o), key=lambda k: k[1])
                xs = [k[1] for k in keys]
                med = [st.median(d[k]) for k in keys]
                p95 = [_q(d[k], 0.95) for k in keys]
                ax.errorbar(xs, med, yerr=[[0] * len(xs), [a - b for a, b in zip(p95, med)]], color=col, marker=mk, mfc=mf,
                            ls=ls, label=f"{p}, {o:g} ms/hop")
        ax.axhline(100, color="black", lw=0.7, ls=":")
        ax.set_yscale("log")
        ax.set_ylim(40, 4000)
        _logy(ax)
        ns = sorted({k[1] for k in d})
        _log2x(ax, ns)
        ax.set_xlabel("Vector dimension $n$")
        ax.set_ylabel("End-to-end latency (ms)")
        _legend_above(ax)
        _save(fig, figdir, "fig_app_e2e", saver)


# scalability
def figs_scalability(res, figdir, read, notes, saver=None):
    rows, parr = read(os.path.join(res, "scale.csv")), read(os.path.join(res, "parallel.csv"))
    if rows:
        nsc = sorted({int(r["n"]) for r in rows})
        fig, ax = plt.subplots(figsize=PANEL)
        ec_all = defaultdict(list)
        for p, col, mk in (("L-DP", C_LDP, "o"), ("HA-DP", C_HADP, "s")):
            for n, ls in zip(nsc, ("-", "--")):
                db = defaultdict(list)
                for r in rows:
                    if r["protocol"] == p and r["exp"] == "db_size" and int(r["n"]) == n:
                        db[int(r["N"])].append(float(r["ms_cp_wall"]) / 1e3)
                        ec_all[int(r["N"])].append(float(r["ms_ec_total"]) / 1e3)
                Ns = sorted(db)
                ax.plot(Ns, [st.mean(db[N]) for N in Ns], color=col, marker=mk, ls=ls,
                        mfc="white" if ls == "--" else col, label=f"{p}, $n$={n}")
        Ns = sorted(ec_all)
        ax.plot(Ns, [st.mean(ec_all[N]) for N in Ns], color="black", marker="^", ms=3, lw=0.9, ls=":")
        ax.text(Ns[-1], st.mean(ec_all[Ns[-1]]) * 0.55, "EC", ha="center", va="top", fontsize=FS_SMALL)
        ax.set_xscale("log")
        ax.set_xticks(Ns)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        _logy(ax)
        ax.set_xlabel("Records $N$ scanned by one query")
        ax.set_ylabel("Time per query (s)")
        _legend_above(ax)
        _save(fig, figdir, "fig_scale_records", saver)
        fig, ax = plt.subplots(figsize=PANEL)
        for p, col, mk in (("L-DP", C_LDP, "o"), ("HA-DP", C_HADP, "s")):
            for n, ls in zip(nsc, ("-", "--")):
                cq = defaultdict(list)
                for r in rows:
                    if r["protocol"] == p and r["exp"] == "concurrency" and int(r["n"]) == n:
                        cq[int(r["Q"])].append(float(r["ms_p95"]))
                Qs = sorted(cq)
                ax.plot(Qs, [st.mean(cq[Q]) for Q in Qs], color=col, marker=mk, ls=ls,
                        mfc="white" if ls == "--" else col, label=f"{p}, $n$={n}")
        Qall = sorted({int(r["Q"]) for r in rows if r["exp"] == "concurrency"})
        ax.set_xscale("log", base=2)
        ax.set_xticks(Qall)
        ax.set_xticklabels([str(q) for q in Qall])
        ax.xaxis.set_minor_locator(NullLocator())
        _logy(ax)
        ax.set_xlabel("Concurrent queries $Q$")
        ax.set_ylabel("CP latency, p95 (ms)")
        _legend_above(ax)
        _save(fig, figdir, "fig_scale_concurrency", saver)
    if parr:
        par = defaultdict(list)
        for r in parr:
            par[(r["protocol"], int(r["n"]), r["op"], int(r["threads"]))].append(float(r["ms"]))
        nmax = max(k[1] for k in par)
        ths = sorted({k[3] for k in par})
        fig, ax = plt.subplots(figsize=PANEL)
        for p, col, mk in (("L-DP", C_LDP, "o"), ("HA-DP", C_HADP, "s")):
            for op, ls, lab in (("CloudEval_product", "-", "CloudEval"), ("IssueToken_fixedbase", "--", "IssueToken")):
                xs = [t for t in ths if (p, nmax, op, t) in par]
                ax.plot(xs, [st.mean(par[(p, nmax, op, t)]) for t in xs], color=col, marker=mk, ls=ls,
                        mfc="white" if ls == "--" else col, label=f"{p}: {lab}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ths)
        ax.set_xticklabels([str(t) for t in ths])
        ax.xaxis.set_minor_locator(NullLocator())
        _logy(ax)
        ax.set_xlabel("Threads")
        ax.set_ylabel(f"Time at $n$={nmax} (ms)")
        _legend_above(ax)
        _save(fig, figdir, "fig_scale_threads", saver)


# extra figures
def figs_extra(res, figdir, read, notes, saver=None):
    """BlindIssue time per token and composition of the end-to-end latency (not in the paper)."""
    rows = read(os.path.join(res, "blindissue.csv"))
    if rows:
        d = defaultdict(list)
        for r in rows:
            d[(r["protocol"], int(r["n"]), int(r["threads"]), r["op"])].append(float(r["ms"]))
        ns = sorted({k[1] for k in d})
        tmax = max(k[2] for k in d)
        fig, ax = plt.subplots(figsize=(3.3, 2.5))
        for p, col, mk in (("L-DP", C_LDP, "o"), ("HA-DP", C_HADP, "s")):
            for th, ls in ((1, "--"), (tmax, "-")):
                xs = [n for n in ns if (p, n, th, "homomorphic_mask") in d]
                ax.plot(xs, [st.mean(d[(p, n, th, "homomorphic_mask")]) / 1e3 for n in xs], color=col, marker=mk, ls=ls,
                        mfc="white" if th == 1 else col, label=f"{p}: offline, {th} thr.")
            xs = [n for n in ns if (p, n, tmax, "issue_on_masked_query") in d]
            ax.plot(xs, [st.mean(d[(p, n, tmax, "issue_on_masked_query")]) / 1e3 for n in xs], color=col, marker="x", ls=":",
                    label=f"{p}: online, {tmax} thr.")
        _logy(ax)
        _log2x(ax, ns)
        ax.set_xlabel("Vector dimension $n$")
        ax.set_ylabel("DP time per token (s)")
        _legend_above(ax, x0=-0.18)
        _save(fig, figdir, "fig_blindissue", saver)
    rows = read(os.path.join(res, "e2e.csv"))
    if rows:
        comp = (("ms_issue", "#f4a300", "issuance (DP)"), ("ms_unmask", "#8c564b", "unmask (CP)"),
                ("ms_eval", "#5b6c8f", "CloudEval (CP)"), ("ms_retrieve", "#2a9d8f", "LocalRetrieve (EC)"),
                ("ms_network_and_io", "#bdbdbd", "network + I/O"))
        d = defaultdict(lambda: defaultdict(list))
        for r in rows:
            k = (r["protocol"], int(r["n"]), r["config"], float(r["owd_ms"]))
            for c in [x[0] for x in comp] + ["ms_e2e"]:
                v = r.get(c)
                d[k][c].append(float(v) if v not in (None, "") else 0.0)
        cfg = "opt-maxT-blind" if any(k[2] == "opt-maxT-blind" for k in d) else "opt-maxT"
        owd = max(k[3] for k in d)
        keys = []
        for p in ("L-DP", "HA-DP"):
            keys += sorted((k for k in d if k[0] == p and k[2] == cfg and k[3] == owd), key=lambda k: k[1])
        fig, ax = plt.subplots(figsize=(3.3, 2.5))
        bottom = [0.0] * len(keys)
        for c, col, lab in comp:
            vals = [st.mean(d[k][c]) for k in keys]
            ax.bar(range(len(keys)), vals, 0.7, bottom=bottom, color=col, label=lab, edgecolor="white", lw=0.3)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_yscale("log")
        ax.set_ylim(5, 4000)
        _logy(ax)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([str(k[1]) for k in keys], rotation=90)
        ax.axvline(len([k for k in keys if k[0] == "L-DP"]) - 0.5, color="black", lw=0.6)
        ax.text(0.25, 0.02, "L-DP", transform=ax.transAxes, fontsize=FS_SMALL, ha="center", va="bottom")
        ax.text(0.75, 0.02, "HA-DP", transform=ax.transAxes, fontsize=FS_SMALL, ha="center", va="bottom")
        ax.axhline(100, color="black", lw=0.7, ls=":")
        ax.set_xlabel("Vector dimension $n$")
        ax.set_ylabel("Mean latency (ms), stacked")
        ax.grid(axis="x", visible=False)
        _legend_above(ax, ncol=3, x0=-0.18)
        _save(fig, figdir, "fig_e2e_composition", saver)


# tables
# Highlighted cells use the color tabhl, defined in the paper's preamble.
HL = "tabhl"


def _bold(s, on=True):
    return f"\\textbf{{{s}}}" if on else s


def _fmt3(x):
    return "--" if x != x else (f"{x:.0f}" if x >= 100 else (f"{x:.1f}" if x >= 10 else f"{x:.2f}"))


def table_micro_paper(res, figdir, read, notes):
    """Unit costs with s.d. and 95% CI."""
    rows = read(os.path.join(res, "micro.csv"))
    if not rows:
        return
    d = defaultdict(list)
    for r in rows:
        d[r["op"]].append(float(r["ms"]))
    labels = [("E_G1", "$\\mathbb{G}_1$ exp."), ("E_G2", "$\\mathbb{G}_2$ exp."), ("E_GT", "$\\mathbb{G}_T$ exp."), ("P", "Pairing"),
              ("P_product32_perpair", "Pairing in a 32-term product, per term"), ("E_G1_fixedbase", "$\\mathbb{G}_1$ exp., fixed base"),
              ("E_G2_fixedbase", "$\\mathbb{G}_2$ exp., fixed base"), ("M_GT_x100", "$\\mathbb{G}_T$ multiplication"),
              ("setup_load_params", "Load curve parameters (once)"), ("setup_fixedbase_table_G1", "$\\mathbb{G}_1$ fixed-base table, per base"),
              ("setup_fixedbase_table_G2", "$\\mathbb{G}_2$ fixed-base table, per base")]
    key = {"E_GT", "P"}
    with open(os.path.join(figdir, "tab_micro_paper.tex"), "w") as f:
        f.write("% Measured unit costs: mean, s.d., 95% CI half-width; generated by py/paper_figs.py\n")
        f.write("\\begin{tabular}{lrrrr}\n\\toprule\nOperation & Mean (ms) & s.d. & 95\\% CI & Iter. \\\\\n\\midrule\n")
        for k, lab in labels:
            if k in d:
                v = d[k]
                pre = f"\\rowcolor{{{HL}}}" if k in key else ""
                f.write(f"{pre}{lab} & {_bold(f'{st.mean(v):.3f}', k in key)} & {st.stdev(v):.3f} & $\\pm${_ci(v):.3f} & {len(v)} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def table_cost_paper(res, figdir, read, sizes, notes, nref=128):
    """Per-query cost by party and phase, one thread."""
    prow, brow, S = read(os.path.join(res, "proto.csv")), read(os.path.join(res, "blindissue.csv")), sizes(res)
    if not (prow and brow and S):
        return
    pd, bd = defaultdict(list), defaultdict(list)
    for r in prow:
        if r["variant"] == "opt" and int(r["n"]) == nref:
            pd[(r["protocol"], r["algo"])].append(float(r["ms"]))
    th = min(int(r["threads"]) for r in brow if int(r["n"]) == nref)
    for r in brow:
        if int(r["n"]) == nref and int(r["threads"]) == th:
            bd[(r["protocol"], r["op"])].append(float(r["ms"]))
    m = lambda d, k: st.mean(d[k]) if d.get(k) else float("nan")
    el = {"L-DP": S[("-", 0, "element_G1")][0], "HA-DP": S[("-", 0, "element_G2")][0]}
    b = lambda p, msg: S.get((p, nref, msg), (0,))[0]
    rows = [
        ("EC", "offline", "BlindFactorGen", "1 $E$", lambda p: m(pd, (p, "BlindFactorGen")), lambda p: el[p]),
        ("DP", "offline", "Encrypt (per record)", "$m{+}1$ / $m{+}2$ $E$", lambda p: m(pd, (p, "Encrypt")), lambda p: b(p, "ciphertext_per_record")),
        ("CP", "offline", "BlindIssue: encrypt mask", "$n$ $E$ + $2n$ fixed-base $E$", lambda p: m(bd, (p, "mask_encrypt")), lambda p: b(p, "blind_mask_ciphertexts")),
        ("DP", "offline", "BlindIssue: homomorphic mask", "$2m$ MSM$_n$ + $2m$ fixed-base $E$", lambda p: m(bd, (p, "homomorphic_mask")), lambda p: b(p, "blind_hatA")),
        ("CP", "offline", "BlindIssue: pre-computation", "$m$ $E$", lambda p: m(bd, (p, "precompute")), lambda p: 0),
        ("EC", "online", "mask query $\\mathbf{u}=\\mathbf{y}+\\mathbf{r}$", "$n$ additions in $\\mathbb{Z}_q$", lambda p: m(bd, (p, "mask_query")), lambda p: b(p, "blind_masked_query_u_plus_tpk")),
        ("DP", "online", "issue token on $\\mathbf{u}$", "$m$ $E$ + $m$ $M$", lambda p: m(bd, (p, "issue_on_masked_query")), lambda p: b(p, "blind_token_parts")),
        ("CP", "online", "unmask token", "$m$ $M$", lambda p: m(bd, (p, "unmask_token")), lambda p: 0),
        ("CP", "online", "CloudEval (per record)", "product of $m{+}1$ / $m{+}2$ $P$", lambda p: m(pd, (p, "CloudEval")), lambda p: b(p, "ct_out")),
        ("EC", "online", "LocalRetrieve (per record)", "1 $E_{\\mathbb{G}_T}$ + BSGS", lambda p: m(pd, (p, "LocalRetrieve")), lambda p: 0),
    ]
    fmt = lambda t: "--" if t != t else (f"{t:.0f}" if t >= 100 else (f"{t:.1f}" if t >= 1 else f"{t:.2f}"))
    with open(os.path.join(figdir, "tab_cost_paper.tex"), "w") as f:
        f.write(f"% Measured per-query cost at n={nref}, one thread (BlindIssue rows: {th} thread); generated by py/paper_figs.py\n")
        f.write("\\begin{tabular}{lllcrrrr}\n\\toprule\n & & & & \\multicolumn{2}{c}{Time (ms)} & \\multicolumn{2}{c}{Sent (bytes)} \\\\\n"
                "\\cmidrule(lr){5-6}\\cmidrule(l){7-8}\n")
        f.write("Party & Phase & Step & Operations & L-DP & HA-DP & L-DP & HA-DP \\\\\n\\midrule\n")
        for party, ph, step, ops, t, by in rows:
            ec_online = party == "EC" and ph == "online"
            cells = [_bold(fmt(t(p)), ec_online) for p in ("L-DP", "HA-DP")] + [str(by(p)) if by(p) else "--" for p in ("L-DP", "HA-DP")]
            pre = f"\\rowcolor{{{HL}}}" if party == "EC" else ""
            f.write(f"{pre}{party} & {ph} & {step} & {ops} & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def table_e2e_paper(res, figdir, read, notes):
    """End-to-end latency, median / 95th percentile."""
    rows = read(os.path.join(res, "e2e.csv"))
    if not rows:
        return
    d = defaultdict(list)
    for r in rows:
        d[(r["protocol"], int(r["n"]), r["config"], float(r["owd_ms"]))].append(float(r["ms_e2e"]))
    cfg = "opt-maxT-blind" if any(k[2] == "opt-maxT-blind" for k in d) else "opt-maxT"
    owds = sorted({k[3] for k in d})
    o0, o1 = owds[0], owds[-1]
    ns = sorted({k[1] for k in d if k[2] == cfg})
    with open(os.path.join(figdir, "tab_e2e_paper.tex"), "w") as f:
        f.write(f"% Measured end-to-end latency, median / p95 (ms), config {cfg}; generated by py/paper_figs.py\n")
        f.write("\\begin{tabular}{@{}rcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{L-DP} & \\multicolumn{2}{c}{HA-DP} \\\\\n"
                "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n")
        f.write(f"$n$ & {o0:g} ms/hop & {o1:g} ms/hop & {o0:g} ms/hop & {o1:g} ms/hop \\\\\n\\midrule\n")
        for n in ns:
            cells = []
            for p in ("L-DP", "HA-DP"):
                for o in (o0, o1):
                    v = d.get((p, n, cfg, o))
                    if v:
                        p95 = _q(v, 0.95)
                        cells.append(_bold(f"{st.median(v):.0f} / {p95:.0f}", p95 <= 100))
                    else:
                        cells.append("--")
            f.write(f"{n} & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    for k in sorted(d):
        if k[2] == cfg and len(d[k]) >= 100:
            v = d[k]
            p, n, c, o = k
            notes.append(f"tail {p} n={n} {c} owd={o:g}: {len(v)} queries, p99 {_q(v, 0.99):.1f} ms, "
                         f"{100 * sum(1 for x in v if x <= 100) / len(v):.1f}% within 100 ms")


def table_blindissue_paper(res, figdir, read, notes):
    """BlindIssue per token at the DP, most threads."""
    rows = read(os.path.join(res, "blindissue.csv"))
    if not rows:
        return
    d = defaultdict(list)
    for r in rows:
        d[(r["protocol"], int(r["n"]), int(r["threads"]), r["op"])].append(float(r["ms"]))
    M = {k: st.mean(v) for k, v in d.items()}
    tmax = max(k[2] for k in d)
    g = lambda p, n, op: M.get((p, n, tmax, op), float("nan"))
    ns = sorted({k[1] for k in d})
    col = f">{{\\columncolor{{{HL}}}}}c"
    with open(os.path.join(figdir, "tab_blindissue_paper.tex"), "w") as f:
        f.write(f"% Measured BlindIssue cost per token at the DP, {tmax} threads; generated by py/paper_figs.py\n")
        f.write(f"\\begin{{tabular}}{{rr{col}r{col}}}\n\\toprule\n")
        f.write(" & \\multicolumn{2}{c}{L-DP} & \\multicolumn{2}{c}{HA-DP} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n")
        f.write("$n$ & offline (s) & \\multicolumn{1}{c}{online (ms)} & offline (s) & \\multicolumn{1}{c}{online (ms)} \\\\\n\\midrule\n")
        for n in ns:
            cells = []
            for p in ("L-DP", "HA-DP"):
                cells.append(_fmt3(g(p, n, "homomorphic_mask") / 1000))
                cells.append(f"{_fmt3(g(p, n, 'issue_on_masked_query'))} / {_fmt3(g(p, n, 'IssueToken_plain_rand_precomputed'))}")
            f.write(f"{n} & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def table_lfw_paper(res, figdir, read, notes, delta_paper="128"):
    """LFW verification: floating-point vs. quantized matcher."""
    fr = read(os.path.join(res, "fr.csv"))
    if not fr:
        return
    lab = fr[0]["label"]
    g = lambda key, src, tn: next((r for r in fr if r["label"] == lab and r["delta"] == key and r["thr_source"] == src and r["threshold_name"] == tn), None)
    with open(os.path.join(figdir, "tab_lfw_paper.tex"), "w") as f:
        f.write(f"% Measured on {lab}; generated by py/paper_figs.py\n")
        f.write("\\begin{tabular}{lrrrrrrr}\n\\toprule\n & & \\multicolumn{2}{c}{FRR at FAR} & & \\multicolumn{3}{c}{Changed decisions} \\\\\n"
                "\\cmidrule(lr){3-4}\\cmidrule(l){6-8}\n")
        f.write("Matcher & EER & $10^{-2}$ & $10^{-3}$ & 10-fold acc. & EER & $10^{-2}$ & $10^{-3}$ \\\\\n\\midrule\n")
        for key in dict.fromkeys(r["delta"] for r in fr if r["label"] == lab):
            e, f2, f3 = g(key, "own", "EER"), g(key, "own", "FAR=1e-2"), g(key, "own", "FAR=1e-3")
            fl = [g(key, "float", tn) for tn in ("EER", "FAR=1e-2", "FAR=1e-3")]
            if not (e and f2 and f3):
                continue
            eer = 100 * (float(e["far"]) + float(e["frr"])) / 2
            nm = "float" if key == "float" else f"$\\Delta=2^{{{int(math.log2(int(key)))}}}$"
            pre = f"\\rowcolor{{{HL}}}" if key == delta_paper else ""
            f.write(f"{pre}{nm} & {eer:.2f}\\% & {100 * float(f2['frr']):.2f}\\% & {100 * float(f3['frr']):.2f}\\% & "
                    f"{100 * float(e['tenfold_acc']):.2f}\\% & " + " & ".join(r["flips_vs_float"] if r else "--" for r in fl) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def table_integrity_paper(res, figdir, read, notes):
    """Integrity tag: accepted results and cost."""
    det, cost = read(os.path.join(res, "integrity_detection.csv")), read(os.path.join(res, "integrity.csv"))
    if not det:
        return
    byk = {(r["protocol"], r["variant"]): r for r in det}
    items = (("honest_correct", "Honest result recovered"), ("wrong_accepted_substitution", "Other record evaluated"),
             ("wrong_accepted_negation", "Result inverted ($s\\to-s$)"), ("wrong_accepted_scale2", "Result squared ($s\\to2s$)"),
             ("wrong_accepted_replay", "Old result replayed, same $z$"), ("wrong_accepted_replay_freshz", "Old result replayed, fresh $z$"),
             ("wrong_accepted_ct_tamper", "Ciphertext tampered"), ("accepted_garbage", "Random $\\mathbb{G}_T$ elements"))
    cm = defaultdict(list)
    for r in cost or []:
        cm[(r["protocol"], r["variant"], r["algo"])].append(float(r["ms"]))
    ncost = cost[0]["n"] if cost else "?"
    trials = det[0]["trials"]
    col = f">{{\\columncolor{{{HL}}}}}c"
    with open(os.path.join(figdir, "tab_integrity_paper.tex"), "w") as f:
        f.write("% Measured: results accepted by the EC out of `trials` (rows 2-8 are wrong results; lower is better) and tag cost\n")
        f.write(f"\\begin{{tabular}}{{lc{col}c{col}}}\n\\toprule\n"
                " & \\multicolumn{2}{c}{L-DP} & \\multicolumn{2}{c}{HA-DP} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}\n")
        f.write(f"Manipulation (of {trials} trials) & plain & \\multicolumn{{1}}{{c}}{{tagged}} & plain & \\multicolumn{{1}}{{c}}{{tagged}} \\\\\n\\midrule\n")
        for key, lab in items:
            cells = []
            for p in ("L-DP", "HA-DP"):
                for v in ("plain", "tagged"):
                    x = byk.get((p, v), {}).get(key, "--")
                    wrong = key != "honest_correct" and x not in ("--", "0")
                    cells.append(_bold(x, wrong))
            f.write(f"{lab} & " + " & ".join(cells) + " \\\\\n")
        f.write("\\midrule\n")
        for algo, lab in (("LocalRetrieve", "LocalRetrieve, EC (ms)"), ("CloudEval", "CloudEval, CP (ms)"), ("IssueToken", "IssueToken, DP (ms)")):
            cells = []
            for p in ("L-DP", "HA-DP"):
                for v in ("plain", "tagged"):
                    x = cm.get((p, v, algo))
                    cells.append(f"{st.mean(x):.1f}" if x else "--")
            f.write(f"{lab}, $n={ncost}$ & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def tables_extra(res, figdir, read, sizes, notes):
    """Tables with the complete data (not in the paper)."""
    rows = read(os.path.join(res, "blindissue.csv"))
    if rows:
        d = defaultdict(list)
        for r in rows:
            d[(r["protocol"], int(r["n"]), int(r["threads"]), r["op"])].append(float(r["ms"]))
        M = {k: st.mean(v) for k, v in d.items()}
        ths = sorted({k[2] for k in d})
        tmax = max(ths)
        g = lambda p, n, th, op: M.get((p, n, th, op), float("nan"))
        with open(os.path.join(figdir, "tab_blindissue_all.tex"), "w") as f:
            f.write("% Measured BlindIssue cost per token; generated by py/paper_figs.py\n")
            f.write("\\begin{tabular}{@{}lrrrrrrrr@{}}\n\\toprule\n")
            f.write(" & & \\multicolumn{2}{c}{DP offline (s)} & CP offline & EC online & \\multicolumn{2}{c}{DP online (ms)} & CP online \\\\\n"
                    "\\cmidrule(lr){3-4}\\cmidrule(lr){7-8}\n")
            f.write(f"Protocol & $n$ & 1 thr. & {tmax} thr. & (ms) & ($\\mu$s) & BlindIssue & IssueToken & (ms) \\\\\n\\midrule\n")
            for p in ("L-DP", "HA-DP"):
                for n in sorted({k[1] for k in d if k[0] == p}):
                    dp1 = g(p, n, 1, "homomorphic_mask") / 1000 if 1 in ths else float("nan")
                    dpm = g(p, n, tmax, "homomorphic_mask") / 1000
                    cpo = g(p, n, tmax, "mask_encrypt") + g(p, n, tmax, "precompute")
                    ec = g(p, n, tmax, "mask_query") * 1000
                    on, ref, cpon = (g(p, n, tmax, op) for op in ("issue_on_masked_query", "IssueToken_plain_rand_precomputed", "unmask_token"))
                    f.write(f"{p} & {n} & " + " & ".join(_fmt3(x) for x in (dp1, dpm, cpo, ec, on, ref, cpon)) + " \\\\\n")
                f.write("\\midrule\n" if p == "L-DP" else "")
            f.write("\\bottomrule\n\\end{tabular}\n")
    rows = read(os.path.join(res, "e2e.csv"))
    if rows:
        d = defaultdict(list)
        thr = {}
        for r in rows:
            k = (r["protocol"], int(r["n"]), r["config"], float(r["owd_ms"]))
            d[k].append(float(r["ms_e2e"]))
            thr[r["config"]] = r["threads"]
        name = {"naive-1t": f"{thr.get('naive-1t', '1')} thr., IssueToken", "opt-maxT": f"{thr.get('opt-maxT', '16')} thr., IssueToken",
                "opt-maxT-blind": f"{thr.get('opt-maxT-blind', '16')} thr., BlindIssue"}
        owds = sorted({k[3] for k in d})
        with open(os.path.join(figdir, "tab_e2e_all.tex"), "w") as f:
            f.write("% Measured end-to-end latency, median / p95 (ms); generated by py/paper_figs.py\n")
            f.write("\\begin{tabular}{@{}llr" + "c" * len(owds) + "@{}}\n\\toprule\n")
            f.write("Protocol & Configuration & $n$ & " + " & ".join(f"{o:g} ms/hop" for o in owds) + " \\\\\n\\midrule\n")
            for p in ("L-DP", "HA-DP"):
                for c in ("naive-1t", "opt-maxT", "opt-maxT-blind"):
                    for n in sorted({k[1] for k in d if k[0] == p and k[2] == c}):
                        cells = [f"{st.median(d[(p, n, c, o)]):.0f} / {_q(d[(p, n, c, o)], 0.95):.0f}" if (p, n, c, o) in d else "--" for o in owds]
                        f.write(f"{p} & {name.get(c, c)} & {n} & " + " & ".join(cells) + " \\\\\n")
                f.write("\\midrule\n" if p == "L-DP" else "")
            f.write("\\bottomrule\n\\end{tabular}\n")
        with open(os.path.join(figdir, "tab_e2e_tail.tex"), "w") as f:
            f.write("% Measured end-to-end latency quantiles where at least 100 queries were run; generated by py/paper_figs.py\n")
            f.write("\\begin{tabular}{@{}llrrrrrrr@{}}\n\\toprule\n")
            f.write("Protocol & Configuration & $n$ & Delay & p50 & p95 & p99 & max & $\\le$100\\,ms \\\\\n\\midrule\n")
            for p in ("L-DP", "HA-DP"):
                for c in ("opt-maxT", "opt-maxT-blind"):
                    for k in sorted(k for k in d if k[0] == p and k[2] == c and len(d[k]) >= 100):
                        v = sorted(d[k])
                        share = 100 * sum(1 for x in v if x <= 100) / len(v)
                        f.write(f"{p} & {name.get(c, c)} & {k[1]} & {k[3]:g} & {st.median(v):.1f} & {_q(v, 0.95):.1f} & {_q(v, 0.99):.1f} & "
                                f"{v[-1]:.1f} & {share:.1f}\\% \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
    rows = read(os.path.join(res, "quant.csv"))
    if rows:
        deltas = sorted({int(r["delta"]) for r in rows})
        with open(os.path.join(figdir, "tab_quant.tex"), "w") as f:
            f.write("% Simulated score error of the quantized encoding; generated by py/paper_figs.py\n")
            f.write("\\begin{tabular}{@{}rrrrrrr@{}}\n\\toprule\n$\\Delta$ & $n$ & s.d., $\\rho<1$ & $1/(\\Delta\\sqrt6)$ & s.d., $\\rho=1$ & "
                    "$|\\mathrm{err}|$ 99.9\\% & $|\\mathrm{err}|$ max \\\\\n\\midrule\n")
            for dl in deltas:
                for n in sorted({int(r["n"]) for r in rows}):
                    sel = [r for r in rows if int(r["delta"]) == dl and int(r["n"]) == n]
                    lo = [float(r["err_std"]) for r in sel if float(r["rho"]) < 1]
                    one = [float(r["err_std"]) for r in sel if float(r["rho"]) == 1]
                    f.write(f"$2^{{{int(math.log2(dl))}}}$ & {n} & {max(lo):.4f} & {1 / (dl * math.sqrt(6)):.4f} & "
                            f"{(one[0] if one else float('nan')):.4f} & {max(float(r['err_abs_p999']) for r in sel):.4f} & "
                            f"{max(float(r['err_abs_max']) for r in sel):.4f} \\\\\n")
                f.write("\\midrule\n" if dl != deltas[-1] else "")
            f.write("\\bottomrule\n\\end{tabular}\n")
            bad = [r for r in rows if r["within_R"] != "true"]
            notes.append(f"quant: {len(rows)} settings, {len(bad)} with |<x^,y^>| > R")
    S = sizes(res)
    if S and any(k[2] == "ec_bsgs_table" for k in S):
        ns = sorted({k[1] for k in S if k[2] == "ec_bsgs_table"})
        pick = [n for n in (16, 128, 512) if n in ns] or ns
        items = (("ec_public_params", "Public parameters", "once"), ("ec_state_z_tpk", "$z$ and $\\mathsf{tpk}$", "per query"),
                 ("ec_bsgs_table", "BSGS table ($m$ elements of $\\mathbb{G}_T$)", "transient"),
                 ("ec_blind_mask_seed", "Mask seed shared with the CP", "once"),
                 ("ec_blind_mask_explicit", "Mask $\\mathbf{r}$, if stored ($n$ elements of $\\mathbb{Z}_q$)", "per query"))
        with open(os.path.join(figdir, "tab_ecmem.tex"), "w") as f:
            f.write("% EC memory in bytes, computed from the JPBC uncompressed encodings (hash-table overhead not included); generated by py/paper_figs.py\n")
            f.write("\\begin{tabular}{@{}ll" + "r" * (2 * len(pick)) + "@{}}\n\\toprule\n")
            f.write(" & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$n={n}$}}" for n in pick) + " \\\\\n")
            f.write("Item & Lifetime & " + " & ".join("L-DP & HA-DP" for _ in pick) + " \\\\\n\\midrule\n")
            for key, lab_, life in items:
                cells = [f"{S[(p, n, key)][0]:,}" if (p, n, key) in S else "--" for n in pick for p in ("L-DP", "HA-DP")]
                f.write(f"{lab_} & {life} & " + " & ".join(cells) + " \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")


def run(res, figdir, read, sizes, notes, args, saver=None):
    _style()
    for fn in (lambda: fig_feasibility(res, figdir, read, notes, saver),
               lambda: figs_protocol(res, figdir, read, notes, saver),
               lambda: figs_application(res, figdir, read, sizes, notes, args, saver),
               lambda: figs_scalability(res, figdir, read, notes, saver),
               lambda: figs_extra(res, figdir, read, notes, saver),
               lambda: table_micro_paper(res, figdir, read, notes),
               lambda: table_cost_paper(res, figdir, read, sizes, notes),
               lambda: table_e2e_paper(res, figdir, read, notes),
               lambda: table_blindissue_paper(res, figdir, read, notes),
               lambda: table_lfw_paper(res, figdir, read, notes),
               lambda: table_integrity_paper(res, figdir, read, notes),
               lambda: tables_extra(res, figdir, read, sizes, notes)):
        try:
            fn()
        except Exception as ex:      # one missing CSV must not hide the rest
            notes.append(f"!! paper figure step failed: {ex!r}")
