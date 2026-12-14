#!/usr/bin/env python3
"""Quantization error of the embedding encoding and its effect on FAR/FRR.

usage: quant.py <results_dir> quick|full               synthetic study, writes quant.csv
       quant.py <results_dir> fr <pairs.npz> [label]   FAR/FRR on real embeddings, writes fr.csv
"""
import csv
import math
import os
import sys

import numpy as np

DELTAS = [32, 64, 128, 256]


def synthetic(res, quick):
    rng = np.random.default_rng(2026)
    ns = [16, 64, 128, 256, 512]
    rhos = [0.0, 0.3, 0.6, 0.9, 1.0]
    pairs = 20_000 if quick else 200_000
    chunk = 10_000
    out = os.path.join(res, "quant.csv")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "delta", "rho", "pairs", "err_mean", "err_std", "err_abs_p99", "err_abs_p999",
                    "err_abs_max", "theory_std", "max_abs_ip", "R_bound", "within_R"])
        for n in ns:
            for rho in rhos:
                errs = {d: [] for d in DELTAS}
                maxip = {d: 0 for d in DELTAS}
                done = 0
                while done < pairs:
                    k = min(chunk, pairs - done)
                    x = rng.standard_normal((k, n))
                    x /= np.linalg.norm(x, axis=1, keepdims=True)
                    t = rng.standard_normal((k, n))
                    t -= np.sum(t * x, axis=1, keepdims=True) * x          # orthogonal to x
                    t /= np.linalg.norm(t, axis=1, keepdims=True)
                    y = rho * x + math.sqrt(max(0.0, 1 - rho * rho)) * t     # unit, <x, y> = rho
                    s = np.einsum("ij,ij->i", x, y)
                    for d in DELTAS:
                        X = np.rint(d * x).astype(np.int64)
                        Y = np.rint(d * y).astype(np.int64)
                        ip = np.einsum("ij,ij->i", X, Y)                     # exact integer inner product
                        maxip[d] = max(maxip[d], int(np.max(np.abs(ip))))
                        errs[d].append(ip / float(d * d) - s)
                    done += k
                for d in DELTAS:
                    e = np.concatenate(errs[d])
                    a = np.abs(e)
                    R = math.ceil((d + math.sqrt(n) / 2) ** 2)
                    # rho = 1: x^ = y^, the two rounding errors coincide and the error std doubles in variance
                    th = 1 / (d * math.sqrt(3)) if rho == 1.0 else 1 / (d * math.sqrt(6))
                    w.writerow([n, d, rho, pairs, f"{e.mean():.3e}", f"{e.std():.4e}", f"{np.quantile(a, 0.99):.4e}",
                                f"{np.quantile(a, 0.999):.4e}", f"{a.max():.4e}", f"{th:.4e}",
                                maxip[d], R, str(maxip[d] <= R).lower()])
                print(f"[quant] n={n} rho={rho}: done ({pairs} pairs per scale)", flush=True)
    print(f"[quant] wrote {out}")


# real embeddings
def rates(score, same, tau):
    acc = score >= tau
    far = float(np.mean(acc[~same])) if np.any(~same) else float("nan")
    frr = float(np.mean(~acc[same])) if np.any(same) else float("nan")
    return far, frr


def eer_threshold(score, same):
    cand = np.unique(score)
    best, bt = 2.0, cand[0]
    for tau in cand[:: max(1, len(cand) // 4000)]:
        far, frr = rates(score, same, tau)
        if abs(far - frr) < best:
            best, bt = abs(far - frr), tau
    return float(bt)


def far_threshold(score, same, target):
    imp = np.sort(score[~same])
    k = int(math.floor(target * len(imp)))            # accept at most k impostors
    if k <= 0:
        return float(np.nextafter(imp[-1], np.inf))
    return float(np.nextafter(imp[-k - 1], np.inf))


def tenfold_accuracy(score, same, fold):
    accs = []
    for f in np.unique(fold):
        te = fold == f
        tr = ~te
        cand = np.unique(score[tr])
        best_t, best_a = cand[0], -1.0
        for tau in cand:
            a = np.mean((score[tr] >= tau) == same[tr])
            if a > best_a:
                best_a, best_t = a, tau
        accs.append(np.mean((score[te] >= best_t) == same[te]))
    return float(np.mean(accs)), float(np.std(accs))


def fr(res, path, label):
    z = np.load(path)
    e1 = np.asarray(z["emb1"], dtype=np.float64)
    e2 = np.asarray(z["emb2"], dtype=np.float64)
    same = np.asarray(z["issame"]).astype(bool)
    fold = np.asarray(z["fold"]) if "fold" in z.files else None
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True)
    P, n = e1.shape
    sf = np.einsum("ij,ij->i", e1, e2)
    scores = {"float": sf}
    info = {}
    for d in DELTAS:
        X = np.rint(d * e1).astype(np.int64)
        Y = np.rint(d * e2).astype(np.int64)
        ip = np.einsum("ij,ij->i", X, Y)
        R = math.ceil((d + math.sqrt(n) / 2) ** 2)
        scores[str(d)] = ip / float(d * d)
        info[str(d)] = (int(np.max(np.abs(ip))) <= R, float(np.max(np.abs(scores[str(d)] - sf))))
    def thresholds(sc):
        return {"EER": eer_threshold(sc, same), "FAR=1e-2": far_threshold(sc, same, 1e-2), "FAR=1e-3": far_threshold(sc, same, 1e-3)}

    ths_float = thresholds(sf)
    out = os.path.join(res, "fr.csv")
    new = not os.path.exists(out)
    with open(out, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["label", "n", "pairs", "genuine", "impostor", "delta", "thr_source", "threshold_name", "threshold", "far", "frr",
                        "flips_vs_float", "max_abs_err", "within_R", "tenfold_acc", "tenfold_sd"])
        for key, sc in scores.items():
            acc = tenfold_accuracy(sc, same, fold) if fold is not None else (float("nan"), float("nan"))
            within, merr = info.get(key, (True, 0.0))
            # thr_source=float: the operating thresholds of the float matcher applied unchanged (decision flips);
            # thr_source=own: thresholds re-set on this matcher's own scores (EER, FRR at a fixed FAR)
            for src, ths in (("float", ths_float), ("own", thresholds(sc))):
                for tn, tau in ths.items():
                    far, frr = rates(sc, same, tau)
                    flips = int(np.sum((sc >= tau) != (sf >= ths_float[tn])))
                    w.writerow([label, n, P, int(same.sum()), int((~same).sum()), key, src, tn, f"{tau:.6f}", f"{far:.6f}", f"{frr:.6f}",
                                flips, f"{merr:.3e}", str(within).lower(), f"{acc[0]:.5f}", f"{acc[1]:.5f}"])
            ow = thresholds(sc)
            print(f"[fr] {label} {key:>5}: flips at float thresholds " + ", ".join(
                f"{tn} {int(np.sum((sc >= t) != (sf >= t)))}" for tn, t in ths_float.items())
                + f"; own thresholds: EER {rates(sc, same, ow['EER'])[0]:.4f}/{rates(sc, same, ow['EER'])[1]:.4f}, "
                + f"FRR@FAR=1e-3 {rates(sc, same, ow['FAR=1e-3'])[1]:.4f}"
                + (f"; 10-fold acc {acc[0]:.4f}" if fold is not None else ""), flush=True)
    print(f"[fr] wrote {out}")


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    res, mode = sys.argv[1], sys.argv[2]
    os.makedirs(res, exist_ok=True)
    if mode in ("quick", "full"):
        synthetic(res, mode == "quick")
    elif mode == "fr":
        fr(res, sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else os.path.splitext(os.path.basename(sys.argv[3]))[0])
    else:
        print(__doc__)
        sys.exit(2)


if __name__ == "__main__":
    main()
