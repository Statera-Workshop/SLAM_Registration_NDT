"""nb_state.py - Phase 5 state-estimation baselines (non-learning, CPU), first-pass check (S-run).

    python p5/nb_state.py --model gicp      # ndt gicp inekf eskf
ndt, gicp  60 random KITTI tracking scan pairs, 2 frames apart (at least 0.5 m of motion), identity initial guess.
           Metric: median relative translation error (error / distance driven). Reference: identity = 1.0.
           Ground truth: OXTS (GPS/IMU) relative pose, itself accurate to a few centimetres only.
inekf      20 simulated walks of 20 s (4 feet, trot gait, IMU 200 Hz, foot kinematics), wrong initial tilt / velocity.
           Metric: position RMSE (m). Reference: IMU integration with the same initial state.
eskf       KITTI tracking OXTS: measured accelerations and angular rates (10 Hz) with simulated position fixes
           (1 Hz, 1 m noise added to the OXTS position). Metric: position RMSE (m). Reference: hold the last fix.
"""
import numpy as np

from navkit import kitti_oxts, oxts_poses, rot_angle, run_model, skew, so3_exp, so3_left_jac, velo_pairs, voxel_down

NOTES = {
    "ndt": "Normal Distributions Transform (Biber & Strasser 2003; 3D point-to-distribution form of Magnusson 2009): "
           "own numpy implementation, voxels 4 / 2 / 1 m coarse to fine, nearest-voxel score, Gauss-Newton with the NDT "
           "score as weight",
    "gicp": "Generalized-ICP (Segal et al. 2009), official small_gicp wheel, 0.25 m voxels, 3 m correspondence limit (about the largest motion of 2 frames)",
    "inekf": "Contact-aided right-invariant EKF (Hartley et al. 2020): own numpy implementation on SE_{2+4}(3) with "
             "IMU biases; simulated quadruped data (no legged dataset on this server)",
    "eskf": "Error-state Kalman filter (Sola 2017): 15 states, own numpy implementation",
}


# ================================================================== scan matching
def score_pairs(run, rng, register, note):
    pairs, own = velo_pairs(rng)
    et, er = [], []
    for i, (tgt, src, T) in enumerate(pairs):
        near = lambda p: p[(np.linalg.norm(p[:, :2], axis=1) > 2.5) & (np.linalg.norm(p, axis=1) < 60)]
        E = np.linalg.inv(T) @ register(near(tgt), near(src))
        et.append(np.linalg.norm(E[:3, 3]) / np.linalg.norm(T[:3, 3]))
        er.append(np.degrees(rot_angle(E[:3, :3])))
        run.log(i, rel_trans_error=et[-1], rot_error_deg=er[-1])
    v = float(np.median(et))
    ok = v < 0.5                                                  # at least half of the motion explained
    return dict(ok=ok, value=v, ref=1.0, metric="median relative translation error (lower is better)",
                reason="less than half the error of no registration" if ok else "not below half of no registration",
                notes=f"{len(pairs)} scan pairs, {np.mean(np.array(et) < 0.2):.2f} within 20 %, median rotation error "
                      f"{np.median(er):.2f} deg, motion {np.median([np.linalg.norm(p[2][:3, 3]) for p in pairs]):.1f} m "
                      f"median, {'sequence' if own else 'default KITTI'} IMU-velodyne calibration{note}")


def m_gicp(rng, run):
    import small_gicp

    def reg(tgt, src):
        r = small_gicp.align(tgt, src, registration_type="GICP", downsampling_resolution=0.25,
                             max_correspondence_distance=3.0, num_threads=1)
        return r.T_target_source
    return score_pairs(run, rng, reg, f", small_gicp {getattr(small_gicp, '__version__', '')}".rstrip())


def m_ndt(rng, run):
    from scipy.spatial import cKDTree

    def cells(p, s):
        k = np.floor(p / s).astype(np.int64)
        _, inv, cnt = np.unique(k, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        mu = np.stack([np.bincount(inv, p[:, i]) / cnt for i in range(3)], 1)
        d = p - mu[inv]
        C = np.stack([[np.bincount(inv, d[:, i] * d[:, j]) for j in range(3)] for i in range(3)]).transpose(2, 0, 1)
        m = cnt >= 6
        mu, C = mu[m], C[m] / (cnt[m] - 1)[:, None, None]
        w, V = np.linalg.eigh(C)
        w = np.maximum(w, np.maximum(0.01 * w[:, 2:], 1e-4))                     # regularised as in the paper
        return mu, (V / w[:, None]) @ V.transpose(0, 2, 1)

    def reg(tgt, src):
        T = np.eye(4)
        src = voxel_down(src, 0.5)
        for s in (4.0, 2.0, 1.0):
            mu, info = cells(tgt, s)
            tree = cKDTree(mu)
            for _ in range(30):
                q = src @ T[:3, :3].T + T[:3, 3]
                d, j = tree.query(q, distance_upper_bound=s)
                m = np.isfinite(d)
                q, j = q[m], j[m]
                e = q - mu[j]
                Ie = np.einsum("nij,nj->ni", info[j], e)
                w = np.exp(-0.5 * np.minimum((e * Ie).sum(1), 50)) + 1e-3
                J = np.zeros((len(q), 3, 6))
                J[:, :, :3] = np.eye(3)
                J[:, 0, 4], J[:, 0, 5], J[:, 1, 3] = q[:, 2], -q[:, 1], -q[:, 2]
                J[:, 1, 5], J[:, 2, 3], J[:, 2, 4] = q[:, 0], q[:, 1], -q[:, 0]
                H = np.einsum("n,nia,nij,njb->ab", w, J, info[j], J, optimize=True)
                b = np.einsum("n,nia,ni->a", w, J, Ie, optimize=True)
                x = -np.linalg.solve(H + 1e-6 * np.eye(6), b)
                D = np.eye(4)
                D[:3, :3], D[:3, 3] = so3_exp(x[3:]), x[:3]
                T = D @ T
                if np.linalg.norm(x[:3]) < 1e-3 and np.linalg.norm(x[3:]) < 1e-4:
                    break
        return T
    return score_pairs(run, rng, reg, "")


# ================================================================== contact-aided InEKF
GRAV = np.array([0, 0, -9.81])


def sim_walk(rng, T=20.0, dt=0.005):
    """Smooth base motion, trot contacts, IMU and body-frame foot positions with noise."""
    n = int(T / dt)
    t = np.arange(n + 1) * dt
    f, ph, am = rng.uniform(0.1, 0.4, (3, 2)), rng.uniform(0, 6.28, (3, 2)), rng.uniform(0.02, 0.08, (3, 2))
    sp = rng.uniform(0.4, 0.8)
    yr, yf, yp = rng.uniform(0.3, 0.8), rng.uniform(0.05, 0.15), rng.uniform(0, 6.28)
    yaw = yr * np.sin(2 * np.pi * yf * t + yp)
    wob = lambda i: (am[i] * np.sin(2 * np.pi * f[i] * t[:, None] + ph[i])).sum(1)
    vx, vy = sp * np.cos(yaw), sp * np.sin(yaw)
    vz = 0.06 * np.cos(2 * np.pi * 2.0 * t)
    v = np.c_[vx, vy, vz]
    a = np.gradient(v, dt, axis=0)
    p = np.r_[[[0, 0, 0.0]], np.cumsum((v[1:] + v[:-1]) / 2 * dt, 0)] + [0, 0, 0.35]
    R = np.stack([_rpy(wob(0)[k], wob(1)[k], yaw[k]) for k in range(n + 1)])
    w = np.array([_log(R[k].T @ R[k + 1]) / dt for k in range(n)])
    f_b = np.einsum("kji,kj->ki", R[:-1], (v[1:] - v[:-1]) / dt - GRAV)
    bg, ba = rng.normal(0, 0.01, 3), rng.normal(0, 0.05, 3)
    gyr = w + bg + rng.normal(0, 0.002 / np.sqrt(dt), (n, 3))
    acc = f_b + ba + rng.normal(0, 0.02 / np.sqrt(dt), (n, 3))
    hip = np.array([[0.2, 0.15], [0.2, -0.15], [-0.2, 0.15], [-0.2, -0.15]])
    per, D = 0.5, np.full((n + 1, 4, 3), np.nan)
    for j in range(4):
        off = 0.0 if j in (0, 3) else per / 2
        cyc = np.floor((t + off) / per).astype(int)
        stance = ((t + off) % per) < 0.6 * per
        for c in np.unique(cyc):
            m = (cyc == c) & stance
            if m.any():
                k = np.where(m)[0][len(np.where(m)[0]) // 2]
                D[m, j] = [*(p[k] + R[k] @ np.r_[hip[j], 0])[:2], 0.0]
    foot = np.einsum("kji,kaj->kai", R, D - p[:, None]) + rng.normal(0, 0.005, D.shape)
    return dt, R, v, p, gyr, acc, foot


def _rpy(r, p, y):
    from navkit import rpy_to_R
    return rpy_to_R(r, p, y)


def _log(R):
    a = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / 2 if a < 1e-7 else v * a / (2 * np.sin(a))


def m_inekf(rng, run):
    sg, sa, sc, sf, sbg, sba = 0.002, 0.02, 0.01, 0.005, 1e-5, 1e-4
    n_x = 9 + 12 + 6                                                             # R v p d1..d4 bg ba
    E = {"filter": [], "imu": []}
    tilt = []
    for i in range(20):
        dt, Rt, vt, pt, gyr, acc, foot = sim_walk(rng)
        axis = rng.normal(0, 1, 2)
        e0 = np.r_[axis / np.linalg.norm(axis) * np.radians(rng.uniform(5, 15)), 0]
        R0, v0 = so3_exp(e0) @ Rt[0], vt[0] + rng.normal(0, 0.3, 3)
        for how in E:
            R, v, p, d = R0.copy(), v0.copy(), pt[0].copy(), np.zeros((4, 3))
            bg, ba = np.zeros(3), np.zeros(3)
            on = np.zeros(4, bool)
            P = np.diag(np.r_[np.full(2, 0.15), 1e-4, np.full(3, 0.3), np.full(3, 1e-3), np.zeros(12),
                              np.full(3, 0.01), np.full(3, 0.05)]) ** 2
            err = np.empty(len(gyr))
            for k in range(len(gyr)):
                if how == "filter":
                    now = np.isfinite(foot[k, :, 0])
                    for j in range(4):
                        s = slice(9 + 3 * j, 12 + 3 * j)
                        if now[j] and not on[j]:                                # new contact: augment the state
                            d[j] = p + R @ foot[k, j]
                            F = np.eye(n_x)
                            F[s, :] = 0
                            F[s, 6:9] = np.eye(3)
                            P = F @ P @ F.T
                            P[s, s] += sf ** 2 * np.eye(3)
                        elif not now[j]:
                            P[s, :], P[:, s] = 0, 0
                    old = [j for j in range(4) if now[j] and on[j]]
                    if old:
                        H = np.zeros((3 * len(old), n_x))
                        z = np.empty(3 * len(old))
                        for a, j in enumerate(old):
                            H[3 * a:3 * a + 3, 6:9] = np.eye(3)
                            H[3 * a:3 * a + 3, 9 + 3 * j:12 + 3 * j] = -np.eye(3)
                            z[3 * a:3 * a + 3] = R @ foot[k, j] + p - d[j]
                        S = H @ P @ H.T + sf ** 2 * np.eye(len(z))
                        K = np.linalg.solve(S, H @ P).T
                        x = -K @ z                                               # X+ = Exp(-K z) X
                        J, Ex = so3_left_jac(x[:3]), so3_exp(x[:3])
                        R, v, p = Ex @ R, Ex @ v + J @ x[3:6], Ex @ p + J @ x[6:9]
                        d = d @ Ex.T + x[9:21].reshape(4, 3) @ J.T
                        bg, ba = bg + x[21:24], ba + x[24:27]
                        IK = np.eye(n_x) - K @ H
                        P = IK @ P @ IK.T + sf ** 2 * K @ K.T
                    on = now
                err[k] = np.sum((p - pt[k]) ** 2)
                w, a = gyr[k] - bg, acc[k] - ba
                if how == "filter":
                    A = np.zeros((n_x, n_x))
                    A[3:6, 0:3], A[6:9, 3:6] = skew(GRAV), np.eye(3)
                    A[0:3, 21:24], A[3:6, 21:24], A[6:9, 21:24] = -R, -skew(v) @ R, -skew(p) @ R
                    A[3:6, 24:27] = -R
                    for j in np.where(on)[0]:
                        A[9 + 3 * j:12 + 3 * j, 21:24] = -skew(d[j]) @ R
                    G = np.zeros((n_x, 18 + 6))
                    G[:21, 0:3] = -A[:21, 21:24]
                    G[3:6, 3:6] = R
                    for j in np.where(on)[0]:
                        G[9 + 3 * j:12 + 3 * j, 6 + 3 * j:9 + 3 * j] = R
                    G[21:27, 18:24] = np.eye(6)
                    q = np.r_[np.full(3, sg), np.full(3, sa), np.full(12, sc), np.full(3, sbg), np.full(3, sba)] ** 2
                    Phi = np.eye(n_x) + A * dt + A @ A * dt ** 2 / 2
                    PG = Phi @ G
                    P = Phi @ P @ Phi.T + (PG * q) @ PG.T * dt
                    P = (P + P.T) / 2
                aw = R @ a + GRAV
                p = p + v * dt + 0.5 * aw * dt ** 2
                v = v + aw * dt
                R = R @ so3_exp(w * dt)
            E[how].append(float(np.sqrt(err.mean())))
            if how == "filter":
                tilt.append(np.degrees(np.arccos(np.clip(R[2] @ Rt[-1][2], -1, 1))))
        run.log(i, position_rmse=E["filter"][-1], imu_only=E["imu"][-1])
    v_, r = float(np.mean(E["filter"])), float(np.mean(E["imu"]))
    return dict(ok=v_ < r, value=v_, ref=r, metric="position RMSE m (lower is better)",
                reason="below IMU integration" if v_ < r else "not below IMU integration",
                notes=f"20 walks of 20 s, initial tilt error 5-15 deg, final tilt error {np.mean(tilt):.2f} deg mean, "
                      f"worst walk {max(E['filter']):.2f} m")


# ================================================================== ESKF on KITTI OXTS
def m_eskf(rng, run):
    dt, every, sp = 0.1, 10, 1.0
    sa, sw, sba, sbw = 0.5, 0.02, 0.01, 0.001
    S_f, S_h, S_i, n_all = 0.0, 0.0, 0.0, 0
    for name, o in kitti_oxts().items():
        Rt, pt = oxts_poses(o)
        n = len(o)
        fix = {k: pt[k] + rng.normal(0, sp, 3) for k in range(0, n, every)}
        R = Rt[0] @ so3_exp(rng.normal(0, [0.02, 0.02, 0.05]))
        p = fix[0].copy()
        v = Rt[0] @ np.array([o[0, 8], o[0, 9], o[0, 10]]) + rng.normal(0, 0.5, 3)
        ba, bg = np.zeros(3), np.zeros(3)
        P = np.diag(np.r_[np.full(3, sp), np.full(3, 0.5), 0.02, 0.02, 0.05, np.full(3, 0.1), np.full(3, 0.005)]) ** 2
        Ri, pi_, vi = R.copy(), p.copy(), v.copy()
        est, imu, hold = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3))
        for k in range(n):
            if k in fix and k:
                H = np.zeros((3, 15))
                H[:, :3] = np.eye(3)
                K = np.linalg.solve(P[:3, :3] + sp ** 2 * np.eye(3), P[:3]).T
                x = K @ (fix[k] - p)
                p, v, R = p + x[:3], v + x[3:6], R @ so3_exp(x[6:9])
                ba, bg = ba + x[9:12], bg + x[12:15]
                IK = np.eye(15) - K @ H
                P = IK @ P @ IK.T + sp ** 2 * K @ K.T
            est[k], imu[k], hold[k] = p, pi_, fix[k - k % every]
            am, wm = o[k, 11:14], o[k, 17:20]                                    # ax ay az (gravity included), wx wy wz
            a = am - ba
            F = np.eye(15)
            F[0:3, 3:6] = np.eye(3) * dt
            F[3:6, 6:9], F[3:6, 9:12] = -R @ skew(a) * dt, -R * dt
            F[6:9, 6:9], F[6:9, 12:15] = so3_exp(-(wm - bg) * dt), -np.eye(3) * dt
            P = F @ P @ F.T + np.diag(np.r_[np.zeros(3), np.full(3, sa), np.full(3, sw), np.full(3, sba),
                                            np.full(3, sbw)]) ** 2 * dt
            aw = R @ a + GRAV
            p, v, R = p + v * dt + aw * dt ** 2 / 2, v + aw * dt, R @ so3_exp((wm - bg) * dt)
            aw = Ri @ am + GRAV
            pi_, vi, Ri = pi_ + vi * dt + aw * dt ** 2 / 2, vi + aw * dt, Ri @ so3_exp(wm * dt)
        e = lambda q: float(((q - pt) ** 2).sum())
        S_f, S_h, S_i, n_all = S_f + e(est), S_h + e(hold), S_i + e(imu), n_all + n
        run.log(int(name), position_rmse=(e(est) / n) ** 0.5, hold_last_fix=(e(hold) / n) ** 0.5)
    v_, r, im = ((s / n_all) ** 0.5 for s in (S_f, S_h, S_i))
    return dict(ok=v_ < r, value=v_, ref=r, metric="position RMSE m (lower is better)",
                reason="below holding the last fix" if v_ < r else "not below holding the last fix",
                notes=f"{len(kitti_oxts())} sequences, {n_all} frames, IMU only {im:.1f} m; fixes are the OXTS position "
                      f"plus {sp:.0f} m noise, so the reference trajectory and the fixes share one source")


if __name__ == "__main__":
    run_model({"ndt": m_ndt, "gicp": m_gicp, "inekf": m_inekf, "eskf": m_eskf}, NOTES, "nbs", "NAV_N")
