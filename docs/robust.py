"""Round 20: robust trigger statistics under heavy-tailed noise.
Compare Gaussian (quadratic), Huber and Student-t potentials for dense (R3)
and event-triggered (R2) inference.  Toy: d=8, K=2, linear Gaussian decoders
G ~ N(0,1)/sqrt(d), z_true ~ N(0,1)/sqrt(d), noise sigma=0.1 plus 10-sigma outliers.
"""
import numpy as np


def psi_and_loss(rv, pot, scale, nu=4.0):
    if pot == "gauss":
        return 0.5 * (rv ** 2).sum(-1), rv
    if pot == "huber":
        a = np.abs(rv)
        loss = np.where(a <= scale, 0.5 * rv ** 2, scale * a - 0.5 * scale ** 2).sum(-1)
        return loss, np.clip(rv, -scale, scale)
    if pot == "student":
        loss = 0.5 * (nu + 1) * np.log1p(rv ** 2 / (nu * scale ** 2)).sum(-1)
        psi = (nu + 1) * rv / (nu * scale ** 2 + rv ** 2)
        return loss, psi
    raise ValueError(pot)


def main():
    r = np.random.default_rng(1)
    d, K, sigma, T = 8, 2, 0.1, 200
    G = r.normal(size=(T, K, d, d)) / np.sqrt(d)
    zt = r.normal(scale=1 / np.sqrt(d), size=(T, d))
    A = np.eye(d)[None] + np.einsum("tkij,tkil->tjl", G, G)
    L = np.linalg.eigvalsh(A)[:, -1]
    eta = (0.8 / L)[:, None]
    GT = np.transpose(G, (0, 1, 3, 2))

    for contam in (0.0, 0.1, 0.2):
        n = r.normal(scale=sigma, size=(T, K, d))
        if contam > 0:
            mask = r.random(size=(T, K, d)) < contam
            n[mask] = r.normal(scale=10 * sigma, size=mask.sum())
        o = np.einsum("tkij,tj->tki", G, zt) + n

        for pot, c in (("gauss", 0.0), ("huber", 1.345), ("huber", 3.0), ("huber", 5.0), ("huber", 10.0), ("student", 10.0)):
            scale = c * sigma
            # ---- dense R3
            Z = np.zeros((T, d))
            for _ in range(4000):
                rv = np.einsum("tkij,tj->tki", G, Z) - o
                _, psi = psi_and_loss(rv, pot, scale)
                g = Z + np.einsum("tkji,tki->tj", GT, psi)
                Z = Z - eta * g
            err_d = np.linalg.norm(Z - zt, axis=1).mean()
            rv = np.einsum("tkij,tj->tki", G, Z) - o
            loss, _ = psi_and_loss(rv, pot, scale)
            print(f"contam={contam:.1f} {pot:8s} c={c:5.3f} dense_err={err_d:.4f} floor_med={np.median(loss):.3f} floor_mean={loss.mean():.3f}", flush=True)

            # ---- event R2: tau sweep around the noise floor
            for tau in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
                Z = np.zeros((T, d))
                ev = np.zeros(T)
                active = np.ones(T, dtype=bool)
                for _ in range(3000):
                    rv = np.einsum("tkij,tj->tki", G, Z) - o
                    loss, psi = psi_and_loss(rv, pot, scale)
                    S = loss > tau
                    trig = S.any(1)
                    gs = Z + np.einsum("tkji,tk,tki->tj", GT, S, psi)
                    Z = np.where(trig[:, None], Z - eta * gs, Z)
                    ev += S.sum(1)
                    active &= trig
                    if not active.any():
                        break
                err_e = np.linalg.norm(Z - zt, axis=1).mean()
                print(f"   tau={tau}: err={err_e:.4f} ev={ev.mean():.1f} halt={1-active.mean():.2f}", flush=True)


if __name__ == "__main__":
    main()
