"""analysis.py -- run comparison (device-to-device, tag vs control) and MCR-ALS for the NanoVNA strain monitor.

MCR-ALS (multivariate curve resolution, alternating least squares): the data matrix D (rows = sweeps or step
means, columns = features or spectrum points) is written as D = C S^T + E with k components; C (concentrations,
here: how much of each effect is present in each sweep) and S (the signature of each effect) are found by
alternating least squares with constraints, as in pyMCR (least squares, then the constraint: negative values set
to zero, closure, fixed known values).

Two ways to use it:
  * exploratory: no calibration runs.  C >= 0, S free (features) or >= 0 (spectra); start from the purest rows
    (successive projections).  The components are only defined up to scale (and, without enough constraints, up
    to rotation): compare them with strain and temperature through the correlations reported.
  * calibrated: calibration runs whose strain (from the stage) and temperature (series value or temperature
    reading) are known.  On those rows C is fixed to the known Delta-strain and Delta-T, so S comes out in
    physical units (e.g. kHz per % and kHz per K for each resonance) and the rotation is fixed; rows of the other
    ('free') runs get C estimated = predicted strain and temperature, compared with the stage strain.

Features work best: two resonance frequencies with different strain/temperature ratios are bilinear in
(Delta-strain, Delta-T) as long as each resonance shifts linearly.  Raw spectra are not bilinear when a resonance
moves by more than its width (a shifted peak is not a sum of fixed spectra), so spectra-MCR needs about two
components per moving peak and is meant for exploring, not for the separation itself.
"""
import csv, json, math, os, time
import numpy as np

TRACK_NUM_SKIP = ("state", "leg", "cond")


def load_track(p, cols):
    track = []
    tp = os.path.join(p, "track.csv")
    if not os.path.isfile(tp):
        return track
    with open(tp) as fh:
        for r in csv.DictReader(fh):
            row = []
            for c in cols:
                v = r.get(c, "")
                if c in TRACK_NUM_SKIP:
                    row.append(v or None); continue
                if v in ("", None, "nan"):
                    row.append(None); continue
                try:
                    row.append(float(v))
                except ValueError:
                    row.append(v)
            track.append(row)
    return track


def load_meta(p):
    f = os.path.join(p, "meta.json")
    try:
        return json.load(open(f))
    except Exception:
        return dict(name=os.path.basename(p))


# ---------------------------------------------------------------- compare runs
def step_means(track, ci, qi, x="auto"):
    """hold sweeps grouped by (cycle, leg, target, condition value): mean of x and of the quantity"""
    g = {}
    for r in track:
        if r[ci["state"]] != "hold" or r[qi] is None or not isinstance(r[qi], float):
            continue
        k = (r[ci["cycle"]] or 1, r[ci["leg"]], r[ci["target_pct"]], r[ci["cond_value"]])
        o = g.setdefault(k, dict(e=[], q=[], c=[], t=[]))
        o["e"].append(r[ci["strain_pct"]]); o["q"].append(r[qi]); o["c"].append(r[ci["cond_value"]]); o["t"].append(r[ci["t_s"]])
    out = []
    for k, o in g.items():
        e = [v for v in o["e"] if isinstance(v, float)]
        c = [v for v in o["c"] if isinstance(v, float)]
        q = np.array(o["q"])
        out.append(dict(cycle=k[0], leg=k[1], target=k[2], cond=k[3], e=float(np.mean(e)) if e else None,
                        c=float(np.mean(c)) if c else None, q=float(q.mean()), sd=float(q.std(ddof=1)) if q.size > 1 else float("nan"),
                        n=int(q.size), t=float(np.mean(o["t"]))))
    out.sort(key=lambda s: s["t"])
    if x == "auto":
        es = [s["e"] for s in out if s["e"] is not None]
        x = "strain" if es and (max(es) - min(es)) > 1e-3 else "cond"
    for s in out:
        s["x"] = s["e"] if x == "strain" else s["c"]
    return out, x


def fit_line(S):
    P = [(s["x"], s["q"]) for s in S if s["x"] is not None and s["leg"] in ("load", "series", "check", None)]
    if len(P) < 2:
        return None
    x = np.array([p[0] for p in P]); y = np.array([p[1] for p in P])
    if np.ptp(x) == 0:
        return None
    b, a = np.polyfit(x, y, 1); res = y - (a + b * x)
    ss = float(np.sum((y - y.mean()) ** 2))
    span = float(np.ptp(a + b * x))
    return dict(slope=float(b), icpt=float(a), r2=1 - float(np.sum(res ** 2)) / ss if ss > 0 else float("nan"),
                nonlin_pct=100 * float(np.max(np.abs(res))) / span if span > 0 else float("nan"), n=len(P))


def compare(root, names, cols, q):
    ci = {c: i for i, c in enumerate(cols)}
    if q not in ci:
        raise ValueError(f"unknown quantity {q}")
    qi = ci[q]; isf = q.startswith("f_")
    sc = 1e-3 if isf else 1.0                                            # frequencies in kHz
    runs = []
    for n in names:
        p = os.path.normpath(os.path.join(root, n))
        if not p.startswith(root):
            continue
        tr = load_track(p, cols); meta = load_meta(p)
        S, xk = step_means(tr, ci, qi)
        for s in S:
            s["q"] *= sc; s["sd"] *= sc
        ft = fit_line(S)
        H = float("nan")
        L = {(s["cycle"], s["target"]): s for s in S if s["leg"] == "load"}
        U = {(s["cycle"], s["target"]): s for s in S if s["leg"] == "unload"}
        d = [U[k]["q"] - L[k]["q"] for k in U if k in L]
        if d:
            H = max(d, key=abs)
        Qcol = {"f_r1_Hz": "Q_r1", "f_r2_Hz": "Q_r2", "f_res_Hz": "Q", "f_gate_Hz": "Q_ring"}.get(q)
        Qv = [r[ci[Qcol]] for r in tr if Qcol and isinstance(r[ci[Qcol]], float)] if Qcol else []
        x0 = [s for s in S if s["x"] is not None]
        base = min(x0, key=lambda s: s["x"])["q"] if x0 else 0.0
        runs.append(dict(name=n, exp=meta.get("exp", ""), device=meta.get("device_id", ""), config=meta.get("config", ""),
                         x=xk, xname=("strain (%)" if xk == "strain" else (next((r[ci["cond"]] for r in tr if r[ci["cond"]]), "condition"))),
                         steps=[dict(x=s["x"], dq=s["q"] - base, sd=s["sd"], leg=s["leg"], cycle=s["cycle"]) for s in S if s["x"] is not None],
                         q0=(ft["icpt"] if ft else None), fit=ft, H=H, Q=float(np.median(Qv)) if Qv else None,
                         ppm=(ft["slope"] / ft["icpt"] * 1e6 if (ft and isf and ft["icpt"]) else None)))
    groups = {}
    for r in runs:
        if r["fit"]:
            groups.setdefault(r["config"] or "—", []).append(r["fit"]["slope"])
    summ = [dict(group=k, n=len(v), mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))
            for k, v in groups.items()]
    return dict(unit=("kHz" if isf else ""), runs=runs, groups=summ)


# ---------------------------------------------------------------- MCR-ALS
def spa(D, k):
    """successive projections: the k most independent rows (purest sweeps) as the starting signatures"""
    R = D.copy(); idx = []
    for _ in range(k):
        i = int(np.argmax(np.sum(R ** 2, axis=1))); idx.append(i)
        v = R[i] / (np.linalg.norm(R[i]) + 1e-30)
        R = R - np.outer(R @ v, v)
    return idx


def svd_rank(D):
    """SVD of the (preprocessed) data: singular values, % variance, cumulative %, and the number of significant
    components by Malinowski's indicator function IND(k) = RE(k) / (c - k)^2, RE(k) = sqrt(sum_{j>k} s_j^2 / (r (c - k))),
    r = max(n, m), c = min(n, m) -- the minimum of IND is where the remaining singular values look like noise.
    With fewer than 3 columns IND is not defined: the rank is then the number of components above 1 % variance."""
    U, s, Vt = np.linalg.svd(D, full_matrices=False)
    lam = s ** 2; tot = float(lam.sum()) or 1.0
    expl = lam / tot * 100; cum = np.cumsum(expl)
    r, c = max(D.shape), min(D.shape)
    ind = []
    for k in range(1, c):
        re = math.sqrt(float(lam[k:].sum()) / (r * (c - k)))
        ind.append(re / (c - k) ** 2)
    if len(ind) >= 2:
        rank = int(np.argmin(ind)) + 1
    else:
        rank = int(max(1, np.sum(expl > 1.0)))
    return dict(U=U, s=s, Vt=Vt, expl=expl, cum=cum, ind=ind, rank=rank)


def mcr_als(D, k, C0=None, S0=None, fixC=None, nonneg_C=True, nonneg_S=False, closure=False, max_iter=500, tol=1e-9):
    """D (n x m) = C (n x k) S^T (k x m).  fixC: n x k with NaN where unknown, known values are imposed every
    iteration (equality constraint).  Returns C, S (m x k), lack of fit %, variance explained %, iterations."""
    n, m = D.shape
    fixed = None if fixC is None else ~np.isnan(fixC)
    if C0 is not None:
        C = C0.copy()
        if fixed is not None:
            C[fixed] = fixC[fixed]
        S = np.linalg.lstsq(C, D, rcond=None)[0].T
    else:
        S = (S0 if S0 is not None else D[spa(D, k)].T).copy()
    ssD = float(np.sum(D ** 2)) + 1e-30; ssC = float(np.sum((D - D.mean(0)) ** 2)) + 1e-30
    err_old = math.inf; it = 0
    for it in range(1, max_iter + 1):
        C = np.linalg.lstsq(S, D.T, rcond=None)[0].T
        if nonneg_C:
            C = np.where(C < 0, 0.0, C)
        if fixed is not None:
            C[fixed] = fixC[fixed]
        if closure:
            C = C / (C.sum(1, keepdims=True) + 1e-30)
        S = np.linalg.lstsq(C, D, rcond=None)[0].T
        if nonneg_S:
            S = np.where(S < 0, 0.0, S)
        if fixed is None or not fixed.any():
            nr = np.linalg.norm(S, axis=0) + 1e-30                       # scale ambiguity: unit-norm signatures
            S = S / nr; C = C * nr
        E = D - C @ S.T; err = float(np.sum(E ** 2))
        if abs(err_old - err) <= tol * ssD:
            break
        err_old = err
    E = D - C @ S.T; sse = float(np.sum(E ** 2))
    return C, S, 100 * math.sqrt(sse / ssD), 100 * (1 - sse / ssC), it


def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) == 0 or np.std(b[ok]) == 0:
        return None
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def mcr(root, cols, load_sweeps, p):
    """p: free (run names), calib (run names), data 'features'|'spectra', features [cols], source 's11'|'s21'|'scatter'|'resid',
    f1, f2 (Hz), rows 'hold'|'means'|'all', k, nonneg_C, nonneg_S, closure, ref (subtract reference row), room_T"""
    ci = {c: i for i, c in enumerate(cols)}
    free = [n for n in p.get("free", []) if n]; calib = [n for n in p.get("calib", []) if n]
    if not free and not calib:
        raise ValueError("choose at least one run")
    data = p.get("data", "features"); rows_mode = p.get("rows", "hold")
    k_auto = str(p.get("k", "auto")).strip().lower() in ("", "auto", "0")
    k = 2 if k_auto else max(1, int(p.get("k")))
    room_T = p.get("room_T"); room_T = float(room_T) if str(room_T or "").strip() else None
    feats = [c for c in p.get("features", []) if c in ci]
    if data == "features" and not feats:
        raise ValueError("tick at least one feature")
    X, info = [], []                                                        # rows of D, row info
    axis = None
    for role, names in (("calib", calib), ("free", free)):
        for nm in names:
            path = os.path.normpath(os.path.join(root, nm))
            if not path.startswith(root):
                continue
            tr = load_track(path, cols); meta = load_meta(path)
            if data == "spectra":
                sw = load_sweeps(path)                                      # list of (t, f, z) complex trace chosen by source
                tmap = {round(r[0], 1): r for r in tr}
                for t, f, z in sw:
                    r = tmap.get(round(t, 1))
                    if r is None:
                        continue
                    m = np.ones(f.size, bool)
                    if p.get("f1"):
                        m &= f >= float(p["f1"])
                    if p.get("f2"):
                        m &= f <= float(p["f2"])
                    if axis is None:
                        axis = f[m]
                    v = np.abs(z[m])
                    if v.size != axis.size:
                        raise ValueError(f"{nm}: sweeps have another span/points than the first run")
                    X.append(v); info.append((role, nm, r))
            else:
                for r in tr:
                    v = [r[ci[c]] for c in feats]
                    if any(not isinstance(x, float) for x in v):
                        continue
                    X.append(np.array(v)); info.append((role, nm, r))
    if not X:
        raise ValueError("no usable rows (are the chosen features filled in these runs?)")
    st = lambda r: r[ci["state"]]
    keep = [i for i, (_, _, r) in enumerate(info) if rows_mode == "all" or st(r) == "hold"]
    if not keep:
        raise ValueError("no hold sweeps in these runs: choose 'all sweeps'")
    X = [X[i] for i in keep]; info = [info[i] for i in keep]
    if rows_mode == "means":                                                # average per run and step
        g = {}
        for v, (role, nm, r) in zip(X, info):
            key = (nm, r[ci["cycle"]], r[ci["leg"]], r[ci["target_pct"]], r[ci["cond_value"]], r[ci["step"]])
            g.setdefault(key, []).append((v, role, r))
        X, info = [], []
        for key, L in g.items():
            X.append(np.mean([a[0] for a in L], 0)); r = list(L[0][2])
            for c in ("t_s", "strain_pct", "temp_C"):
                vals = [a[2][ci[c]] for a in L if isinstance(a[2][ci[c]], float)]
                r[ci[c]] = float(np.mean(vals)) if vals else None
            info.append((L[0][1], key[0], r))
    D = np.array(X, float)
    n = D.shape[0]

    def num(r, c):
        v = r[ci[c]]
        return v if isinstance(v, float) else None

    strain = np.array([num(r, "strain_pct") if num(r, "strain_pct") is not None else np.nan for _, _, r in info])
    temp = np.array([np.nan] * n)
    for i, (_, _, r) in enumerate(info):
        T = num(r, "temp_C")
        if T is None and r[ci["cond"]] and "temp" in str(r[ci["cond"]]).lower():
            T = num(r, "cond_value")
        if T is None:
            T = room_T
        temp[i] = np.nan if T is None else T
    # reference row: lowest strain (and lowest temperature) of the first run
    ref_on = bool(p.get("ref", data == "features"))
    e0 = float(np.nanmin(strain)) if np.isfinite(strain).any() else 0.0
    T0 = float(np.nanmin(temp)) if np.isfinite(temp).any() else 0.0
    if ref_on:
        sel = np.where((np.nan_to_num(strain, nan=1e9) <= e0 + 0.5) & ((np.nan_to_num(temp, nan=T0) <= T0 + 0.5)))[0]
        if sel.size == 0:
            sel = np.arange(min(3, n))
        D = D - D[sel].mean(0)
    scale = np.ones(D.shape[1])
    if data == "features":
        scale = D.std(0); scale[scale == 0] = 1.0
        D = D / scale
    SV = svd_rank(D); sv = SV["s"]; expl = SV["expl"].tolist()
    if k_auto:
        k = SV["rank"]
    D_raw = D
    if p.get("denoise") and k < min(D.shape):                               # keep only the first k SVD components
        D = (SV["U"][:, :k] * sv[:k]) @ SV["Vt"][:k]
    roles = np.array([i[0] for i in info])
    known_names = []
    C0 = fixC = None
    if calib:
        Kc = []
        if np.isfinite(strain[roles == "calib"]).any() and np.nanstd(strain[roles == "calib"]) > 0:
            Kc.append(("strain (%)", strain - e0))
        if np.isfinite(temp[roles == "calib"]).any() and np.nanstd(temp[roles == "calib"]) > 0:
            Kc.append(("temperature (K)", temp - T0))
        if not Kc:
            raise ValueError("calibration runs: strain and temperature do not vary in them, nothing to calibrate on")
        known_names = [a for a, _ in Kc]
        k = max(k, len(Kc))
        fixC = np.full((n, k), np.nan)
        for j, (_, v) in enumerate(Kc):
            fixC[roles == "calib", j] = v[roles == "calib"]
        C0 = np.nan_to_num(fixC.copy(), nan=0.0)
        C0[roles == "free"] = 0.0
        for j, (_, v) in enumerate(Kc):                                     # start the free rows from their known values
            C0[roles == "free", j] = np.nan_to_num(v[roles == "free"], nan=0.0)
        if k > len(Kc):                                                     # extra free components from the residual
            Sk = np.linalg.lstsq(C0[:, :len(Kc)], D, rcond=None)[0]
            Rz = D - C0[:, :len(Kc)] @ Sk
            idx = spa(Rz, k - len(Kc))
            C0[:, len(Kc):] = np.abs(Rz @ np.linalg.pinv(Rz[idx]))
    S0 = None
    if C0 is None and p.get("init") == "svd":                               # purest rows of the rank-k SVD reconstruction
        Dk = (SV["U"][:, :k] * sv[:k]) @ SV["Vt"][:k]; S0 = Dk[spa(Dk, k)].T
    C, S, lof, r2, it = mcr_als(D, k, C0=C0, S0=S0, fixC=fixC, nonneg_C=bool(p.get("nonneg_C", not calib)) and not calib,
                                nonneg_S=bool(p.get("nonneg_S", data == "spectra")), closure=bool(p.get("closure", False)))
    if D is not D_raw:
        E_ = D_raw - C @ S.T; lof = 100 * math.sqrt(float(np.sum(E_ ** 2)) / (float(np.sum(D_raw ** 2)) + 1e-30))
    S_phys = S * scale[:, None]                                             # back to feature units
    names = [known_names[j] if j < len(known_names) else f"component {j + 1}" for j in range(k)]
    comps = []
    for j in range(k):
        c = dict(name=names[j], r_strain=_corr(C[:, j], strain), r_temp=_corr(C[:, j], temp))
        if j < len(known_names) and (roles == "free").any():
            act = (strain - e0) if names[j].startswith("strain") else (temp - T0)
            fr = (roles == "free") & np.isfinite(act)
            if fr.any():
                c["rmse_free"] = float(np.sqrt(np.mean((C[fr, j] - act[fr]) ** 2)))
        if data == "features":
            isf = [f.startswith("f_") for f in feats]
            c["sig"] = [dict(feature=f, value=float(S_phys[i, j] * (1e-3 if isf[i] else 1.0)),
                             unit=("kHz" if isf[i] else "") + (" per " + ("%" if names[j].startswith("strain") else "K" if names[j].startswith("temp") else "unit"))) for i, f in enumerate(feats)]
        comps.append(c)
    resol = None
    if known_names and data == "features" and len(feats) >= len(known_names):
        # one-sweep resolution: noise of each feature (residual sd) propagated through the sensitivities
        E = (D_raw - C @ S.T) * scale; sig = E.std(0, ddof=1); sig[sig == 0] = np.inf
        K = S_phys[:, :len(known_names)]
        Wk = K / sig[:, None]
        try:
            cov = np.linalg.inv(Wk.T @ Wk); sv_k = np.linalg.svd(Wk, compute_uv=False)
            resol = dict(sd=[float(math.sqrt(max(cov[j, j], 0))) for j in range(len(known_names))],
                         cond=float(sv_k[0] / sv_k[-1]) if sv_k[-1] > 0 else float("inf"),
                         noise=[dict(feature=f, sd=float(sig[i] * (1e-3 if f.startswith("f_") else 1.0)), unit="kHz" if f.startswith("f_") else "")
                                for i, f in enumerate(feats)])
            for j, c in enumerate(comps[:len(known_names)]):
                c["sd_one_sweep"] = resol["sd"][j]
        except np.linalg.LinAlgError:
            resol = dict(sd=None, cond=float("inf"), noise=[])
    out_dir = os.path.join(root, "_analysis", "mcr_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "C.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "role", "t_s", "strain_pct", "temp_C", "state", "cond", "cond_value"] + names)
        for i, (role, nm, r) in enumerate(info):
            w.writerow([nm, role, r[ci["t_s"]], "" if np.isnan(strain[i]) else strain[i], "" if np.isnan(temp[i]) else temp[i],
                        r[ci["state"]], r[ci["cond"]] or "", r[ci["cond_value"]] if r[ci["cond_value"]] is not None else ""] + [f"{v:.8g}" for v in C[i]])
    ax_lab = feats if data == "features" else [f"{v:.0f}" for v in axis]
    with open(os.path.join(out_dir, "S.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["feature" if data == "features" else "f_Hz"] + names)
        for i, a in enumerate(ax_lab):
            w.writerow([a] + [f"{v:.8g}" for v in S_phys[i]])
    with open(os.path.join(out_dir, "svd.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["k", "singular_value", "variance_pct", "cumulative_pct", "IND"])
        for i, (a, b) in enumerate(zip(sv, expl)):
            w.writerow([i + 1, f"{a:.8g}", f"{b:.6g}", f"{SV['cum'][i]:.6g}", f"{SV['ind'][i]:.6g}" if i < len(SV["ind"]) else ""])
    summ = dict(settings=p, n_rows=n, n_cols=D.shape[1], k=k, lof_pct=lof, var_expl_pct=r2, iterations=it, components=comps, resolution=resol,
                reference=dict(strain_pct=e0, temp_C=T0 if np.isfinite(temp).any() else None, subtracted=ref_on))
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
    st_ = max(1, n // 3000)
    nsc = min(4, len(sv))
    scores = (SV["U"][:, :nsc] * sv[:nsc])
    svd_out = dict(expl=expl[:12], cum=SV["cum"][:12].tolist(), ind=SV["ind"][:12], rank=SV["rank"], denoised=bool(p.get("denoise")),
                   scores=scores[::max(1, n // 3000)].T.round(6).tolist(),
                   loadings=(SV["Vt"][:nsc] * (scale if data == "features" else 1.0)).tolist(),
                   r_strain=[_corr(scores[:, j], strain) for j in range(nsc)], r_temp=[_corr(scores[:, j], temp) for j in range(nsc)])
    with open(os.path.join(out_dir, "svd_scores.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "t_s", "strain_pct", "temp_C"] + [f"score{j + 1}" for j in range(nsc)])
        for i, (role, nm, r) in enumerate(info):
            w.writerow([nm, r[ci["t_s"]], "" if np.isnan(strain[i]) else strain[i], "" if np.isnan(temp[i]) else temp[i]] + [f"{v:.8g}" for v in scores[i]])
    summ["svd"] = dict(rank=SV["rank"], k_used=k, expl_pct=expl[:12], cum_pct=SV["cum"][:12].tolist(), r_strain=svd_out["r_strain"], r_temp=svd_out["r_temp"])
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
    return dict(summ, folder=os.path.relpath(out_dir, root).replace("\\", "/"), svd=svd_out,
                rows=dict(run=[i[1] for i in info][::st_], role=[i[0] for i in info][::st_],
                          t=[i[2][ci["t_s"]] for i in info][::st_], strain=[None if np.isnan(v) else float(v) for v in strain][::st_],
                          temp=[None if np.isnan(v) else float(v) for v in temp][::st_]),
                C=C[::st_].T.round(6).tolist(),
                S=dict(axis=(feats if data == "features" else (axis / 1e6).round(6).tolist()), values=S_phys.T.tolist()),
                names=names)


# ---------------------------------------------------------------- 2x2 (n x 2) inversion on a calibration grid
def _terms(e, T, model):
    t = [np.ones_like(e), e, T]
    if model == "quadratic":
        t += [e * e, T * T, e * T]
    return np.stack(t, -1)


def invert(root, cols, p):
    """Classical calibration and inversion.  Calibration states = step means of the hold sweeps of the calibration
    runs (each run, condition value, target strain, cycle, leg), with strain from the stage and temperature from
    temp_C, a temperature condition value or 'room T'.  Each feature (f1, f2, ...) is fitted as
    f = a + k_e de + k_T dT  (linear)  [+ e2 de^2 + t2 dT^2 + x de dT  (quadratic)],  de, dT from the reference
    (lowest strain, lowest temperature).  Inversion: least squares for (de, dT) per measurement (Gauss-Newton for the
    quadratic model).  Reported: coefficients (kHz and ppm per % and per K), fit residual per feature, recovered
    strain/temperature RMSE on the calibration states, leave-one-state-out RMSE (each state predicted by a fit
    without it), range-scaled condition number, one-sweep sigma (repeatability within states propagated), and for
    the free runs the recovered strain and temperature of every sweep."""
    ci = {c: i for i, c in enumerate(cols)}
    calib = [n for n in p.get("calib", []) if n]; free = [n for n in p.get("free", []) if n and n not in calib]
    feats = [c for c in (p.get("features") or ["f_r1_Hz", "f_r2_Hz"]) if c in ci]
    model = p.get("model", "linear")
    room_T = p.get("room_T"); room_T = float(room_T) if str(room_T or "").strip() else None
    if not calib:
        raise ValueError("choose the calibration runs (the grid)")
    if len(feats) < 2:
        raise ValueError("two features at least (f1 and f2) to separate strain and temperature")

    def T_of(r):
        v = r[ci["temp_C"]]
        if not isinstance(v, float) and r[ci["cond"]] and "temp" in str(r[ci["cond"]]).lower() and isinstance(r[ci["cond_value"]], float):
            v = r[ci["cond_value"]]
        return v if isinstance(v, float) else room_T

    def F_of(r):
        v = [r[ci[c]] for c in feats]
        return np.array(v, float) if all(isinstance(x, float) for x in v) else None

    states, within = [], []
    for nm in calib:
        path = os.path.normpath(os.path.join(root, nm))
        if not path.startswith(root):
            continue
        g = {}
        for r in load_track(path, cols):
            if r[ci["state"]] != "hold":
                continue
            Fv, T, e = F_of(r), T_of(r), r[ci["strain_pct"]]
            if Fv is None or T is None or not isinstance(e, float):
                continue
            key = (r[ci["cond_value"]], r[ci["target_pct"]], r[ci["cycle"]], r[ci["leg"]], r[ci["step"]])
            g.setdefault(key, []).append((Fv, T, e))
        for key, L in g.items():
            Fm = np.mean([a[0] for a in L], 0)
            states.append(dict(run=nm, F=Fm, T=float(np.mean([a[1] for a in L])), e=float(np.mean([a[2] for a in L])), n=len(L),
                               c=key[0] if isinstance(key[0], float) else None, t=key[1] if isinstance(key[1], float) else None))
            if len(L) > 1:
                within.append(np.array([a[0] for a in L]) - Fm)
    if len(states) < (4 if model == "linear" else 7):
        raise ValueError(f"only {len(states)} calibration states with strain, temperature and both features: "
                         "the grid needs temperature (camera, typed, a temperature series, or 'room T') and strain steps")
    E = np.array([s["e"] for s in states]); T = np.array([s["T"] for s in states]); Fm = np.array([s["F"] for s in states])
    if np.ptp(E) == 0 or np.ptp(T) == 0:
        raise ValueError("the calibration states must vary in strain AND in temperature")
    e0, T0 = float(E.min()), float(T.min())
    de, dT = E - e0, T - T0

    def fit(idx):
        X = _terms(de[idx], dT[idx], model)
        return np.linalg.lstsq(X, Fm[idx], rcond=None)[0]                 # (nterms x nfeat)

    def inv(coef, Fv, x0=None):
        a = coef[0]; K = coef[1:3].T                                       # nfeat x 2
        x = np.linalg.lstsq(K, Fv - a, rcond=None)[0] if x0 is None else np.array(x0, float)
        if model == "quadratic":
            for _ in range(20):
                ee, tt = x
                f = _terms(np.array([ee]), np.array([tt]), model)[0] @ coef
                J = np.stack([coef[1] + 2 * ee * coef[3] + tt * coef[5], coef[2] + 2 * tt * coef[4] + ee * coef[5]], -1)
                dx = np.linalg.lstsq(J, Fv - f, rcond=None)[0]; x = x + dx
                if np.all(np.abs(dx) < 1e-7):
                    break
        return x

    allidx = np.arange(len(states)); coef = fit(allidx)
    res = Fm - _terms(de, dT, model) @ coef
    rec = np.array([inv(coef, Fm[i]) for i in allidx])
    loso = np.array([inv(fit(np.delete(allidx, i)), Fm[i]) for i in allidx])
    rm = lambda a: float(np.sqrt(np.mean(a ** 2)))
    K = coef[1:3].T                                                         # nfeat x 2 (per %, per K)
    rng = np.array([np.ptp(de), np.ptp(dT)])
    sv = np.linalg.svd(K * rng[None, :], compute_uv=False)
    rep = np.concatenate(within).std(0, ddof=1) if within else np.abs(res).std(0)
    rep[rep == 0] = np.inf
    try:
        W = K / rep[:, None]; cov = np.linalg.inv(W.T @ W); sig = np.sqrt(np.maximum(np.diag(cov), 0)).tolist()
    except np.linalg.LinAlgError:
        sig = [float("inf"), float("inf")]
    f0 = coef[0]
    coeffs = []
    names = ["a", "k_e", "k_T"] + (["k_ee", "k_TT", "k_eT"] if model == "quadratic" else [])
    for j, ft in enumerate(feats):
        isf = ft.startswith("f_"); u = 1e-3 if isf else 1.0
        coeffs.append(dict(feature=ft, unit="kHz" if isf else "", a=float(coef[0, j]), k_e=float(coef[1, j] * u), k_T=float(coef[2, j] * u),
                           ppm_e=float(coef[1, j] / f0[j] * 1e6) if isf else None, ppm_T=float(coef[2, j] / f0[j] * 1e6) if isf else None,
                           quad=[float(c * u) for c in coef[3:, j]] if model == "quadratic" else None,
                           fit_rmse=float(rm(res[:, j]) * u), repeat_sd=float(rep[j] * u) if np.isfinite(rep[j]) else None))
    ratio_e = coeffs[0]["k_e"] / coeffs[1]["k_e"] if coeffs[1]["k_e"] else None
    ratio_T = coeffs[0]["k_T"] / coeffs[1]["k_T"] if coeffs[1]["k_T"] else None
    # free runs: every sweep
    fr = []
    for nm in free:
        path = os.path.normpath(os.path.join(root, nm))
        if not path.startswith(root):
            continue
        prev = None
        for r in load_track(path, cols):
            Fv = F_of(r)
            if Fv is None or (p.get("free_rows") == "hold" and r[ci["state"]] != "hold"):
                continue
            x = inv(coef, Fv, prev); prev = x if model == "quadratic" else None
            fr.append(dict(run=nm, t=r[ci["t_s"]], e=float(x[0] + e0), T=float(x[1] + T0), stage=r[ci["strain_pct"]],
                           Tk=T_of(r), state=r[ci["state"]], rev=r[ci["rev"]], rph=r[ci["rev_phase"]]))
    err_e = [x["e"] - x["stage"] for x in fr if isinstance(x["stage"], float)]
    err_T = [x["T"] - x["Tk"] for x in fr if isinstance(x["Tk"], float)]
    summ = dict(model=model, features=feats, n_states=len(states), reference=dict(strain_pct=e0, temp_C=T0), coefficients=coeffs,
                ratio_k_e=ratio_e, ratio_k_T=ratio_T, cond_range_scaled=float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
                rmse_e=rm(rec[:, 0] - de), rmse_T=rm(rec[:, 1] - dT), loso_e=rm(loso[:, 0] - de), loso_T=rm(loso[:, 1] - dT),
                sigma_one_sweep=dict(strain_pct=sig[0], temp_K=sig[1]),
                free=dict(n=len(fr), rmse_e_vs_stage=rm(np.array(err_e)) if err_e else None, rmse_T_vs_known=rm(np.array(err_T)) if err_T else None,
                          bias_e=float(np.mean(err_e)) if err_e else None))
    out_dir = os.path.join(root, "_analysis", "inversion_" + time.strftime("%Y%m%d_%H%M%S")); os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "states.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "strain_pct", "temp_C", "n"] + feats + ["recovered_strain_pct", "recovered_temp_C", "loso_strain_pct", "loso_temp_C"])
        for i, st in enumerate(states):
            w.writerow([st["run"], f"{st['e']:.5g}", f"{st['T']:.5g}", st["n"]] + [f"{v:.10g}" for v in st["F"]] +
                       [f"{rec[i, 0] + e0:.5g}", f"{rec[i, 1] + T0:.5g}", f"{loso[i, 0] + e0:.5g}", f"{loso[i, 1] + T0:.5g}"])
    with open(os.path.join(out_dir, "free.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["run", "t_s", "state", "rev", "rev_phase", "stage_strain_pct", "known_temp_C", "recovered_strain_pct", "recovered_temp_C"])
        for x in fr:
            w.writerow([x["run"], x["t"], x["state"], x["rev"] if x["rev"] is not None else "", x["rph"] if x["rph"] is not None else "",
                        x["stage"] if x["stage"] is not None else "", x["Tk"] if x["Tk"] is not None else "", f"{x['e']:.5g}", f"{x['T']:.5g}"])
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=str)
    st_ = max(1, len(fr) // 4000)
    return dict(summ, folder=os.path.relpath(out_dir, root).replace("\\", "/"),
                states=[dict(e=s["e"], T=s["T"], c=s["c"], t=s["t"], d=[float(v) for v in (s["F"] - f0)], re=float(rec[i, 0] + e0), rT=float(rec[i, 1] + T0),
                             le=float(loso[i, 0] + e0), lT=float(loso[i, 1] + T0)) for i, s in enumerate(states)],
                rows=fr[::st_])
