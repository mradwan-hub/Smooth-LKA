
"""
smooth_lka_simulation.py
========================
Simulation framework for "Smooth Lane Keep Assist via Robust (Proactive) Path Planning
to the Lane Centre" (third-order Bezier path, speed-dependent initial curvature,
path-based triggering against internal safety boundaries).

Implements, step by step, the equations of the detailed design:
  [1]-[6]  chord frame, relative angles, chord length, driving direction
  [7]-[11] cubic Bezier with symmetric control points {bM, (1-b)M}
  [12]-[13] local -> global transformation
  [14]-[16] heading / steering admissibility
  [17] and quadratic A b^2 + B b + C = 0 for the initial-curvature constraint
plus a closed-form admissible initial-curvature interval (u = 1/b reformulation)
used for robust projection, and a reactive (distance-to-line) LKA baseline.

Usage:   python smooth_lka_simulation.py          -> figures in ./figures, metrics.json
Requires numpy, scipy, matplotlib.
"""
import os, time, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

OUT = os.environ.get("LKA_OUT", "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "lines.linewidth": 1.1, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.dpi": 300, "figure.dpi": 110})
C_PROP, C_REAC, C_NONE = "#1b9e3a", "#d62728", "#7f7f7f"

# ----------------------------------------------------------------- parameters
P = dict(
    l=2.8,            # wheelbase [m]
    w_v=1.85,         # vehicle width [m]
    w_l=3.60,         # lane width [m]
    d_margin=0.40,    # internal safety-boundary offset (vehicle edge to marking) [m]
    tau=0.15,         # steering actuator time constant [s]
    phi_rate=0.06,    # max front-wheel angle rate [rad/s]
    phi_max=0.50,     # max front-wheel angle [rad]
    dt=0.02,          # simulation and planning cycle [s] (50 Hz)
    a_lat_max=2.0,    # comfort lateral acceleration limit [m/s^2]
    L_det=80.0,       # maximum trusted detection range [m]
    T_prev=0.30,      # curvature preview (receding-horizon tracking) [s]
    n_path=50,        # samples per planned path
    adaptive_horizon=1.0,  # 1: shorten goal distance while active if path violates boundary
    rel_ey=0.15, rel_epsi=np.deg2rad(0.4), t_min_active=1.0,   # hand-back logic
    # reactive baseline (distance-to-line triggered PD)
    d_on=0.25, d_off=0.55, psi_rel=np.deg2rad(0.3), L_pd=12.0, a_lka=3.0,
)
P["e_safe"] = P["w_l"] / 2 - P["w_v"] / 2 - P["d_margin"]   # centre-line offset limit

B_MIN, B_MAX = 0.05, 0.95


def wrap(a):
    """normalise angle(s) to [-pi, pi)  (design note: [0,360[ -> [-180,180[)"""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ======================================================= Bezier path planner
def bezier_local(M, t0, tf, b, n=50):
    """Eq. [10]-[11] and their derivatives in the chord frame (x_P, y_P)."""
    t = np.linspace(0.0, 1.0, n)
    xp = 3*b*M*t + 3*M*(1-3*b)*t**2 - 2*M*(1-3*b)*t**3
    yp = 3*b*M*t0*t - 3*b*M*(2*t0+tf)*t**2 + 3*b*M*(t0+tf)*t**3
    dx = 3*b*M + 6*M*(1-3*b)*t - 6*M*(1-3*b)*t**2
    ddx = 6*M*(1-3*b) - 12*M*(1-3*b)*t
    dy = 3*b*M*t0 - 6*b*M*(2*t0+tf)*t + 9*b*M*(t0+tf)*t**2
    ddy = -6*b*M*(2*t0+tf) + 18*b*M*(t0+tf)*t
    kap = (dx*ddy - dy*ddx) / np.power(dx*dx + dy*dy, 1.5)
    return t, xp, yp, dx, dy, kap


def kappa_of_u(u, M, t0, tf):
    """initial curvature as function of u = 1/b  (from eq. [17])"""
    return 2.0 / (3.0*M*(1+t0*t0)**1.5) * ((t0-tf)*u - t0*u*u)


def kappa_interval(M, t0, tf):
    """closed-form admissible initial-curvature interval for b in [B_MIN, B_MAX]"""
    ulo, uhi = 1/B_MAX, 1/B_MIN
    us = [ulo, uhi]
    if abs(t0) > 1e-12:
        ustar = (t0 - tf) / (2*t0)
        if ulo < ustar < uhi:
            us.append(ustar)
    ks = [kappa_of_u(u, M, t0, tf) for u in us]
    return min(ks), max(ks)


def solve_b(M, t0, tf, kappa):
    """A b^2 + B b + C = 0, A=9M^2(1+t0^2)^1.5 k, B=6M(tf-t0), C=6M t0 (design doc),
    solved in the equivalent form t0 u^2 + (tf-t0) u + 1.5 M (1+t0^2)^1.5 k = 0, u=1/b.
    Root closest to b = 1/3 (uniform parametrisation) is selected."""
    ulo, uhi = 1/B_MAX, 1/B_MIN
    a2, a1, a0 = t0, (tf - t0), 1.5*M*(1+t0*t0)**1.5*kappa
    if abs(a2) < 1e-10:
        if abs(a1) < 1e-10:
            return 1/3
        roots = [-a0/a1]
    else:
        D = a1*a1 - 4*a2*a0
        if D < 0:
            if D > -1e-12: D = 0.0
            else: return None
        sq = np.sqrt(D)
        roots = [(-a1+sq)/(2*a2), (-a1-sq)/(2*a2)]
    roots = [u for u in roots if ulo - 1e-6 <= u <= uhi + 1e-6]
    if not roots:
        return None
    return 1.0 / min(roots, key=lambda r: abs(r - 3.0))


def plan_bezier(x0, y0, th0, xf, yf, thf, kappa_des, kappa_lim, n=50):
    """Full planner: eq.[1]-[6] frame, curvature projection, eq.[10]-[13] path."""
    dx, dy = xf - x0, yf - y0
    M = np.hypot(dx, dy)                          # eq. [3]
    alpha = np.arctan2(dy, dx)                    # eq. [1] (quadrant-corrected atan)
    r0, rf = float(wrap(th0 - alpha)), float(wrap(thf - alpha))   # eq. [2]
    direction = "Forward"                         # eq. [6]
    hp = np.pi/2
    if r0 < -hp and rf < -hp: r0 += np.pi; rf += np.pi; direction = "Backward"
    elif r0 > hp and rf > hp: r0 -= np.pi; rf -= np.pi; direction = "Backward"
    elif r0 < -hp and rf > hp: r0 += np.pi; rf -= np.pi; direction = "Backward"
    elif r0 > hp and rf < -hp: r0 -= np.pi; rf += np.pi; direction = "Backward"
    if abs(r0) >= hp or abs(rf) >= hp:
        return None                               # discard (no path)
    t0, tf = np.tan(r0), np.tan(rf)               # eq. [4]-[5]
    klo, khi = kappa_interval(M, t0, tf)
    lo, hi = max(klo, -kappa_lim), min(khi, kappa_lim)
    comfort_ok = lo <= hi
    k0 = float(np.clip(kappa_des, lo, hi)) if comfort_ok else (klo if abs(klo) < abs(khi) else khi)
    b = solve_b(M, t0, tf, k0)
    if b is None:
        b = 1/3
    t, xp, yp, dxp, dyp, kap = bezier_local(M, t0, tf, b, n)
    ca, sa = np.cos(alpha), np.sin(alpha)
    X = x0 + xp*ca - yp*sa                        # eq. [12]
    Y = y0 + xp*sa + yp*ca                        # eq. [13]
    TH = np.arctan2(dyp, dxp) + alpha             # eq. [14]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    cpl = np.array([[0, 0], [b*M, b*M*t0], [(1-b)*M, -b*M*tf], [M, 0]])
    cpg = np.c_[x0 + cpl[:, 0]*ca - cpl[:, 1]*sa, y0 + cpl[:, 0]*sa + cpl[:, 1]*ca]
    return dict(x=X, y=Y, th=TH, s=s, kappa=kap, b=b, M=M, alpha=alpha, t0=t0, tf=tf,
                k0=k0, k_int=(klo, khi), comfort_ok=comfort_ok, ctrl=cpg, ctrl_local=cpl,
                xp=xp, yp=yp, direction=direction)


# ================================================================ road model
def build_road(segments, ds=0.1):
    """segments: list of (length, k_start, k_end) -> clothoid/arc/straight chain"""
    ks = [np.linspace(k0, k1, int(round(L/ds)), endpoint=False) for L, k0, k1 in segments]
    k = np.concatenate(ks)
    s = np.arange(len(k)) * ds
    psi = np.concatenate([[0.0], np.cumsum(k[:-1]*ds)])
    pm = psi + 0.5*k*ds
    x = np.concatenate([[0.0], np.cumsum(np.cos(pm[:-1])*ds)])
    y = np.concatenate([[0.0], np.cumsum(np.sin(pm[:-1])*ds)])
    return dict(s=s, x=x, y=y, psi=psi, k=k, ds=ds, tree=cKDTree(np.c_[x, y]))


def frenet(road, px, py):
    px, py = np.atleast_1d(px), np.atleast_1d(py)
    _, i = road["tree"].query(np.c_[px, py])
    ddx, ddy = px - road["x"][i], py - road["y"][i]
    c, s_ = np.cos(road["psi"][i]), np.sin(road["psi"][i])
    return road["s"][i] + ddx*c + ddy*s_, -ddx*s_ + ddy*c, i


def goal_at_range(road, i_v, xv, yv, L):
    """lane-centre point at the maximum trusted detection range (circle intersection)"""
    j1 = min(i_v + int(1.5*L/road["ds"]), len(road["s"]) - 1)
    d = np.hypot(road["x"][i_v:j1] - xv, road["y"][i_v:j1] - yv)
    hit = np.nonzero(d >= L)[0]
    j = i_v + (hit[0] if len(hit) else len(d) - 1)
    return road["x"][j], road["y"][j], road["psi"][j]


# ================================================================ simulation
def simulate(road, v, method, drv_gain=1.0, drv_bias=0.0, drv_prev=0.5, T=40.0,
             s_start=20.0, ey0=0.0, epsi0=0.0, prm=None, keep_plans=False):
    p = dict(P); p.update(prm or {})
    p["e_safe"] = p["w_l"]/2 - p["w_v"]/2 - p["d_margin"]
    l, dt = p["l"], p["dt"]
    i0 = int(s_start/road["ds"])
    psi_r = road["psi"][i0]
    x = road["x"][i0] - ey0*np.sin(psi_r); y = road["y"][i0] + ey0*np.cos(psi_r)
    th = psi_r + epsi0
    phi = np.arctan(l*road["k"][i0]*drv_gain + l*drv_bias)
    active, t_act = False, 0.0
    klim = p["a_lat_max"]/v**2
    kpd_y, kpd_psi = 2/p["L_pd"]**2, 2/p["L_pd"]
    n = int(T/dt)
    log = {k: np.zeros(n) for k in ["t", "s", "ey", "epsi", "phi", "ay", "kr", "act", "x", "y", "kcmd", "maxpath"]}
    plans, first_plan, tplan = [], None, []
    for k in range(n):
        s, ey, iv = frenet(road, x, y); s, ey, iv = s[0], ey[0], iv[0]
        epsi = float(wrap(th - road["psi"][iv])); kr = road["k"][iv]
        kr_prev = np.interp(s + v*drv_prev, road["s"], road["k"])
        k_drv = drv_gain*kr_prev + drv_bias
        kcmd, maxpath = k_drv, np.nan
        if method == "reactive":
            side = np.sign(ey) if ey != 0 else 1.0
            d_line = p["w_l"]/2 - abs(ey) - p["w_v"]/2
            if not active and d_line < p["d_on"] and epsi*side > 0:
                active = True
            if active:
                corr = np.clip(-kpd_y*ey - kpd_psi*epsi, -p["a_lka"]/v**2, p["a_lka"]/v**2)
                kcmd = kr + corr
                if d_line > p["d_off"] or epsi*side < -p["psi_rel"]:
                    active = False
        elif method == "proposed":
            xg, yg, thg = goal_at_range(road, iv, x, y, p["L_det"])
            k_veh = np.tan(phi)/l
            t1 = time.perf_counter()
            pl = plan_bezier(x, y, th, xg, yg, thg, k_veh, klim, p["n_path"])
            tplan.append(time.perf_counter() - t1)
            if pl is not None:
                _, eyp, _ = frenet(road, pl["x"], pl["y"])
                maxpath = np.max(np.abs(eyp))
                viol = maxpath >= p["e_safe"]
                if not active and viol:
                    active, t_act = True, 0.0
                    if first_plan is None:
                        first_plan = dict(pl, eyp=eyp, sp=frenet(road, pl["x"], pl["y"])[0],
                                          veh=(x, y, th), goal=(xg, yg, thg), t=k*dt)
                if active:
                    trk = pl
                    if viol and p["adaptive_horizon"]:
                        # robust horizon adaptation: longest goal distance whose path is admissible
                        best = (maxpath, pl)
                        for fac in (0.85, 0.7, 0.55, 0.45, 0.35):
                            Lc = max(fac*p["L_det"], 20.0)
                            xg2, yg2, thg2 = goal_at_range(road, iv, x, y, Lc)
                            pl2 = plan_bezier(x, y, th, xg2, yg2, thg2, k_veh, klim, p["n_path"])
                            if pl2 is None:
                                continue
                            m2 = np.max(np.abs(frenet(road, pl2["x"], pl2["y"])[1]))
                            if m2 < best[0]:
                                best = (m2, pl2)
                            if m2 < p["e_safe"]:
                                break
                        trk = best[1]
                    kcmd = np.interp(v*p["T_prev"], trk["s"], trk["kappa"])
                    t_act += dt
                    if (t_act > p["t_min_active"] and not viol and abs(ey) < p["rel_ey"]
                            and abs(epsi) < p["rel_epsi"]):
                        active = False
                if keep_plans and k % 25 == 0:
                    plans.append(dict(x=pl["x"], y=pl["y"], t=k*dt, active=active))
        phi_cmd = np.clip(np.arctan(l*kcmd), -p["phi_max"], p["phi_max"])
        phi += np.clip((phi_cmd - phi)/p["tau"]*dt, -p["phi_rate"]*dt, p["phi_rate"]*dt)
        for key, val in zip(["t", "s", "ey", "epsi", "phi", "ay", "kr", "act", "x", "y", "kcmd", "maxpath"],
                            [k*dt, s, ey, epsi, phi, v*v*np.tan(phi)/l, kr, float(active), x, y, kcmd, maxpath]):
            log[key][k] = val
        th += v*np.tan(phi)/l*dt
        x += v*np.cos(th)*dt; y += v*np.sin(th)*dt
    log["jerk"] = np.gradient(log["ay"], dt)
    log["phidot"] = np.gradient(log["phi"], dt)
    log["v"] = v; log["first_plan"] = first_plan; log["plans"] = plans
    log["tplan_us"] = 1e6*np.mean(tplan) if tplan else np.nan
    log["p"] = p
    return log


def metrics(lg):
    p = lg["p"]
    d_line = p["w_l"]/2 - np.abs(lg["ey"]) - p["w_v"]/2
    act = lg["act"] > 0.5
    n_act = int(np.sum(np.diff(act.astype(int)) == 1) + (1 if act[0] else 0))
    ay_rel = lg["ay"] - lg["v"]**2*lg["kr"]          # lateral accel. beyond road demand
    return dict(max_abs_ey=float(np.max(np.abs(lg["ey"]))),
                min_dist_to_line=float(np.min(d_line)),
                peak_ay=float(np.max(np.abs(lg["ay"]))),
                peak_ay_corr=float(np.max(np.abs(ay_rel))),
                rms_ay_corr=float(np.sqrt(np.mean(ay_rel**2))),
                peak_jerk=float(np.max(np.abs(lg["jerk"]))),
                rms_jerk=float(np.sqrt(np.mean(lg["jerk"]**2))),
                rms_steer_rate_deg=float(np.rad2deg(np.sqrt(np.mean(lg["phidot"]**2)))),
                n_activations=n_act,
                active_time_pct=float(100*np.mean(act)),
                time_near_edge_s=float(np.sum(d_line < 0.20)*p["dt"]),
                rms_ey=float(np.sqrt(np.mean(lg["ey"]**2))))


# ================================================================ scenarios
def road_straight():
    return build_road([(1500, 0, 0)])

def road_curve(R=500):
    k = 1/R
    return build_road([(150, 0, 0), (100, 0, k), (550, k, k), (100, k, 0), (500, 0, 0)])

def road_scurve(R=400):
    k = 1/R
    return build_road([(100, 0, 0), (80, 0, k), (220, k, k), (160, k, -k), (220, -k, -k),
                       (80, -k, 0), (500, 0, 0)])


def lane_lines(road, off):
    return road["x"] - off*np.sin(road["psi"]), road["y"] + off*np.cos(road["psi"])


# ================================================================ figures
def fig_bezier_geometry():
    M, th_r0, th_rf = 80.0, np.deg2rad(-4.0), np.deg2rad(-2.0)
    t0, tf = np.tan(th_r0), np.tan(th_rf)
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.9))
    cmap = plt.cm.viridis
    for j, b in enumerate([0.15, 0.25, 1/3, 0.42, 0.5]):   # b <= 0.5: inner control points keep their order
        _, xp, yp, _, _, kap = bezier_local(M, t0, tf, b, 200)
        c = cmap(j/4)
        ax[0].plot(xp, yp, color=c, label=f"$b$={b:.2f}")
        cp = np.array([[0, 0], [b*M, b*M*t0], [(1-b)*M, -b*M*tf], [M, 0]])
        ax[0].plot(cp[:, 0], cp[:, 1], "o--", color=c, ms=2.5, lw=0.6)
        ax[1].plot(xp, kap*1e3, color=c, label=f"$b$={b:.2f}")
    ax[0].set_xlabel("$x_P$ [m]"); ax[0].set_ylabel("$y_P$ [m]")
    ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=5.8, handlelength=1.6, columnspacing=0.8)
    ax[0].set_title("(a) path and control polygon")
    ax[1].set_xlabel("$x_P$ [m]"); ax[1].set_ylabel("curvature $\\kappa$ [1/km]")
    ax[1].set_title("(b) curvature along path")
    bb = np.linspace(0.03, 0.99, 400)
    kk = kappa_of_u(1/bb, M, t0, tf)
    ax[2].axvspan(0.5, 1.0, color="0.88", lw=0, zorder=0)
    ax[2].text(0.75, -5.6, "$b>1/2$: control\npolygon folds\n(Remark 2)", fontsize=5.5, ha="center", va="center", color="0.3")
    ax[2].plot(bb, kk*1e3, "k")
    for v, ls in [(15, ":"), (25, "--"), (35, "-.")]:
        ax[2].axhline(2.0/v**2*1e3, color="tab:blue", ls=ls, lw=0.8, label=f"$\\pm a_{{lat,max}}/v^2$, $v$={v} m/s")
        ax[2].axhline(-2.0/v**2*1e3, color="tab:blue", ls=ls, lw=0.8)
    ax[2].axvline(1/3, color="gray", lw=0.6); ax[2].text(0.345, 6, "$b$=1/3", fontsize=6)
    ax[2].set_ylim(-10, 10); ax[2].set_xlim(0, 1)
    ax[2].set_xlabel("$b$ [-]"); ax[2].set_ylabel("initial curvature $\\kappa_0$ [1/km]")
    ax[2].set_title("(c) $\\kappa_0(b)$ and comfort bounds")
    ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=5.8, ncol=1)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig02_bezier_geometry.png", bbox_inches="tight", pad_inches=0.03); plt.close(fig)


def fig_speed_curvature():
    v = np.linspace(5, 40, 200)
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4))
    for a, ls in [(1.0, ":"), (1.5, "--"), (2.0, "-"), (2.5, "-.")]:
        ax[0].semilogy(v*3.6, a/v**2, ls=ls, color="k", label=f"$a_{{lat,max}}$={a} m/s$^2$")
    ax[0].set_xlabel("speed [km/h]"); ax[0].set_ylabel("$\\kappa_{lim}$ [1/m]")
    ax[0].set_title("(a) speed-dependent curvature limit"); ax[0].legend()
    # same geometric situation planned at different speeds, with an aggressive desired k0
    for j, vv in enumerate([10, 15, 20, 25, 30, 35]):
        klim = 2.0/vv**2
        pl = plan_bezier(0, 0, np.deg2rad(-3), 80, 0.0, 0.0, 1.0, klim, 200)
        ay = vv**2*pl["kappa"]
        ax[1].plot(pl["x"], ay, color=plt.cm.plasma(j/6), label=f"v={vv} m/s, b={pl['b']:.2f}")
    ax[1].axhline(2.0, color="gray", ls="--", lw=0.7); ax[1].axhline(-2.0, color="gray", ls="--", lw=0.7)
    ax[1].set_xlabel("longitudinal distance [m]"); ax[1].set_ylabel("$a_{lat}=v^2\\kappa$ [m/s$^2$]")
    ax[1].set_title("(b) planned lateral acceleration (max-curvature request)"); ax[1].legend(ncol=2)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig03_speed_curvature.png"); plt.close(fig)


def fig_concept(road, lg):
    fp = lg["first_plan"]; p = lg["p"]
    if fp is None: return
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw=dict(width_ratios=[1, 1.6]))
    xv, yv, thv = fp["veh"]
    i_v = frenet(road, xv, yv)[2][0]; sl = slice(max(i_v-200, 0), min(i_v+1100, len(road["s"])))
    for off, st, c in [(p["w_l"]/2, "-", "k"), (-p["w_l"]/2, "-", "k"), (0, "--", "k"),
                       (p["e_safe"], "--", "tab:brown"), (-p["e_safe"], "--", "tab:brown")]:
        X, Y = lane_lines(road, off); ax[0].plot(X[sl], Y[sl], st, color=c, lw=0.8)
    ax[0].plot(fp["x"], fp["y"], color=C_PROP, lw=1.6, label="planned Bezier path")
    ax[0].plot(fp["ctrl"][:, 0], fp["ctrl"][:, 1], "o:", color="tab:green", ms=3, lw=0.6, label="control points")
    ang = np.linspace(thv-0.5, thv+0.5, 60)
    ax[0].fill(np.r_[xv, xv+p["L_det"]*np.cos(ang)], np.r_[yv, yv+p["L_det"]*np.sin(ang)], color="#9c9ccf", alpha=0.25, label="detection range")
    ax[0].plot(*fp["goal"][:2], "o", color="purple", label="goal at lane centre")
    ax[0].plot(xv, yv, "s", color="tab:blue", label="vehicle")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
    ax[0].set_title("(a) top view at activation"); ax[0].legend(loc="upper left", fontsize=5.5)
    s0 = fp["sp"][0]
    ax[1].plot(fp["sp"]-s0, fp["eyp"], color=C_PROP, lw=1.6, label="planned path $e_y$")
    for off, st, c, lab in [(p["w_l"]/2, "-", "k", "lane marking"), (-p["w_l"]/2, "-", "k", None),
                            (p["e_safe"], "--", "tab:brown", "internal safety boundary"),
                            (-p["e_safe"], "--", "tab:brown", None), (0, "--", "k", "lane centre")]:
        ax[1].axhline(off, ls=st, color=c, lw=0.8, label=lab)
    j = np.argmax(np.abs(fp["eyp"]))
    ax[1].plot(fp["sp"][j]-s0, fp["eyp"][j], "o", mfc="none", mec="red", ms=10, label="touch point -> activate LKA")
    ax[1].set_xlabel("distance ahead along lane [m]"); ax[1].set_ylabel("lateral offset $e_y$ [m]")
    ax[1].set_ylim(-2.2, 2.2); ax[1].set_title(f"(b) lane frame (lateral exaggerated), t={fp['t']:.2f} s, b={fp['b']:.2f}")
    ax[1].legend(loc="lower right", fontsize=5.5)
    fig.tight_layout(); fig.savefig(f"{OUT}/fig01_concept_activation.png"); plt.close(fig)


def fig_timeseries(logs, labels, colors, name, title):
    p = logs[0]["p"]
    fig, ax = plt.subplots(5, 1, figsize=(7.0, 7.2), sharex=True)
    for lg, lab, c in zip(logs, labels, colors):
        t = lg["t"]
        ax[0].plot(t, np.where(np.abs(lg["ey"]) < 2.5, lg["ey"], np.nan), color=c, label=lab)
        if lab == "No LKA (driver only)":
            continue
        ax[1].plot(t, lg["ay"], color=c)
        ax[2].plot(t, lg["jerk"], color=c, lw=0.8)
        ax[3].plot(t, np.rad2deg(lg["phi"]), color=c)
        if True:
            ax[4].step(t, lg["act"] + (0.0 if c == C_PROP else 1.2), color=c, where="post")
    for off, st, cc in [(p["w_l"]/2 - p["w_v"]/2, "-", "k"), (-(p["w_l"]/2 - p["w_v"]/2), "-", "k"),
                        (p["e_safe"], "--", "tab:brown"), (-p["e_safe"], "--", "tab:brown")]:
        ax[0].axhline(off, ls=st, color=cc, lw=0.7)
    ax[0].set_ylabel("$e_y$ [m]"); ax[0].legend(loc="upper right", ncol=3); ax[0].set_ylim(-2.3, 2.3)
    ax[0].set_title(title)
    ax[1].plot(logs[0]["t"], logs[0]["v"]**2*logs[0]["kr"], "k:", lw=0.8, label="road demand $v^2\\kappa_r$")
    ax[1].axhline(p["a_lat_max"], color="gray", ls="--", lw=0.6); ax[1].axhline(-p["a_lat_max"], color="gray", ls="--", lw=0.6)
    ax[1].set_ylabel("$a_y$ [m/s$^2$]"); ax[1].legend(loc="upper right")
    ax[2].set_ylabel("jerk [m/s$^3$]")
    ax[3].set_ylabel("$\\varphi$ [deg]")
    ax[4].set_yticks([0.5, 1.7]); ax[4].set_yticklabels(["proposed", "reactive"])
    ax[4].set_ylabel("LKA active"); ax[4].set_xlabel("time [s]")
    fig.align_ylabels(ax); fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


def fig_topview(road, logs, labels, colors, name, title):
    p = logs[0]["p"]
    fig, ax = plt.subplots(1, 1, figsize=(7.0, 2.6))
    s = road["s"]
    ax.fill_between(s, -p["w_l"]/2, p["w_l"]/2, color="0.93")
    for off, st, c in [(p["w_l"]/2, "-", "k"), (-p["w_l"]/2, "-", "k"), (0, "--", "k"),
                       (p["e_safe"], "--", "tab:brown"), (-p["e_safe"], "--", "tab:brown")]:
        ax.plot(s, np.full_like(s, off), st, color=c, lw=0.7)
    for lg, lab, c in zip(logs, labels, colors):
        eyv = np.where(np.abs(lg["ey"]) < 2.5, lg["ey"], np.nan)
        ax.plot(lg["s"], eyv, color=c, label=lab)
        ax.fill_between(lg["s"], eyv-p["w_v"]/2, eyv+p["w_v"]/2, color=c, alpha=0.08)
    ax2 = ax.twinx(); ax2.plot(s, road["k"]*1e3, color="tab:blue", lw=0.7, alpha=0.6); ax2.set_ylabel("road curvature [1/km]", color="tab:blue")
    ax2.grid(False)
    ax.set_xlim(logs[0]["s"][0], logs[0]["s"][-1]); ax.set_ylim(-2.3, 2.3)
    ax.set_xlabel("distance along road s [m]"); ax.set_ylabel("lateral position $e_y$ [m]")
    ax.set_title(title); ax.legend(loc="lower left", ncol=3)
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


def fig_metrics_bar(res):
    keys = [("peak_ay_corr", "peak corrective $a_y$ [m/s$^2$]"), ("peak_jerk", "peak jerk [m/s$^3$]"),
            ("rms_jerk", "RMS jerk [m/s$^3$]"), ("min_dist_to_line", "min. distance to marking [m]"),
            ("n_activations", "number of activations [-]"), ("time_near_edge_s", "time < 0.2 m from marking [s]")]
    scen = list(res.keys())
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 4.0))
    w = 0.38; xx = np.arange(len(scen))
    for a, (k, lab) in zip(ax.ravel(), keys):
        a.bar(xx-w/2, [res[s]["reactive"][k] for s in scen], w, color=C_REAC, label="reactive LKA")
        a.bar(xx+w/2, [res[s]["proposed"][k] for s in scen], w, color=C_PROP, label="proposed")
        a.set_xticks(xx); a.set_xticklabels(scen); a.set_title(lab)
    ax[0, 0].legend()
    fig.tight_layout(); fig.savefig(f"{OUT}/fig08_metrics_comparison.png"); plt.close(fig)


def fig_sweep(xs, rr, rp, xlabel, name, title, extra_line=None):
    keys = [("peak_ay", "peak $|a_y|$ [m/s$^2$]"), ("peak_jerk", "peak jerk [m/s$^3$]"),
            ("min_dist_to_line", "min. distance to marking [m]"), ("n_activations", "activations [-]")]
    fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.1))
    for a, (k, lab) in zip(ax, keys):
        if rr is not None: a.plot(xs, [m[k] for m in rr], "o-", color=C_REAC, ms=3, label="reactive")
        a.plot(xs, [m[k] for m in rp], "s-", color=C_PROP, ms=3, label="proposed")
        a.set_xlabel(xlabel); a.set_title(lab)
    if extra_line is not None:
        ax[0].plot(xs, extra_line, "k:", lw=0.8, label="road demand")
    ax[0].legend()
    fig.suptitle(title, fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/{name}.png"); plt.close(fig)


# ================================================================ main
def main():
    res, allm = {}, {}
    fig_bezier_geometry(); fig_speed_curvature()

    # S1 straight road, slow drift (driver curvature bias)
    r1 = road_straight()
    kw1 = dict(drv_gain=1.0, drv_bias=-1/2500, T=40.0)
    L1 = {m: simulate(r1, 25.0, m, **kw1) for m in ["none", "reactive", "proposed"]}
    # S2 single curve, understeering driver
    r2 = road_curve(500)
    kw2 = dict(drv_gain=0.80, drv_bias=0.0, T=42.0, s_start=20)
    L2 = {m: simulate(r2, 25.0, m, keep_plans=(m == "proposed"), **kw2) for m in ["none", "reactive", "proposed"]}
    # S3 S-curve, understeering driver
    r3 = road_scurve(400)
    kw3 = dict(drv_gain=0.80, drv_bias=0.0, T=42.0)
    L3 = {m: simulate(r3, 22.0, m, **kw3) for m in ["none", "reactive", "proposed"]}

    labs = ["No LKA (driver only)", "Reactive LKA", "Proposed smooth LKA"]
    cols = [C_NONE, C_REAC, C_PROP]
    for tag, road, L, ttl in [("S1", r1, L1, "S1: straight road, slow drift, v = 90 km/h"),
                              ("S2", r2, L2, "S2: curve R = 500 m, understeering driver, v = 90 km/h"),
                              ("S3", r3, L3, "S3: S-curve R = 400 m, understeering driver, v = 79 km/h")]:
        fig_topview(road, [L["none"], L["reactive"], L["proposed"]], labs, cols,
                    f"fig_{tag}_lane_view", ttl)
        fig_timeseries([L["none"], L["reactive"], L["proposed"]], labs, cols, f"fig_{tag}_timeseries", ttl)
        res[tag] = {m: metrics(L[m]) for m in ["reactive", "proposed"]}
        res[tag]["none"] = metrics(L["none"])
        res[tag]["plan_time_us_python"] = L["proposed"]["tplan_us"]
    fig_concept(r2, L2["proposed"])
    fig_metrics_bar({k: v for k, v in res.items()})

    # speed sweep on S-curve R=700
    r4 = road_scurve(700); speeds = [15, 20, 25, 30, 35]
    sr = [metrics(simulate(r4, v, "reactive", drv_gain=0.8, T=min(42, 1050/v))) for v in speeds]
    sp = [metrics(simulate(r4, v, "proposed", drv_gain=0.8, T=min(42, 1050/v))) for v in speeds]
    fig_sweep(speeds, sr, sp, "speed [m/s]", "fig09_speed_sweep", "Speed sweep (S-curve R = 700 m, understeering driver)",
              extra_line=[v**2/700 for v in speeds])
    # detection range sweep on S2
    ranges = [30, 50, 70, 90, 110]
    rp = [metrics(simulate(r2, 25.0, "proposed", prm=dict(L_det=L), **kw2)) for L in ranges]
    rr = [res["S2"]["reactive"]]*len(ranges)
    fig_sweep(ranges, rr, rp, "detection range $L_{det}$ [m]", "fig10_range_sweep",
              "Sensitivity to maximum trusted detection range (S2)")
    # ablation: fixed horizon (no adaptive goal distance) and no initial-curvature continuity
    abl = {}
    for tag, road, v, kw in [("S1", r1, 25.0, kw1), ("S2", r2, 25.0, kw2), ("S3", r3, 22.0, kw3)]:
        abl[tag] = dict(fixed_horizon=metrics(simulate(road, v, "proposed", prm=dict(adaptive_horizon=0.0), **kw)))
    allm = dict(ablation=abl, scenarios=res, speed_sweep=dict(speeds=speeds, reactive=sr, proposed=sp),
                range_sweep=dict(ranges=ranges, proposed=rp), params={k: float(v) for k, v in P.items()})
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump(allm, f, indent=1)
    return allm


if __name__ == "__main__":
    m = main()
    for s, d in m["scenarios"].items():
        print(s, {k: {kk: round(vv, 3) for kk, vv in v.items()} if isinstance(v, dict) else round(v, 1) for k, v in d.items()})
