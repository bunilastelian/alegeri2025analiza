"""Regional ecological model with disjoint fitting, calibration and test folds."""
from collections import defaultdict
import unicodedata

import numpy as np

from transfer_model import GROUPS, station_inputs, station_seed

KEYS = ("cod_secție", "Județ", "Localitate", "Secție")
MIN_REGION = 60
PENALTY = 0.2


def region(county, place):
    label = unicodedata.normalize("NFD", str(county).upper()).encode("ascii", "ignore").decode()
    if label.strip() in ("STRAINATATE", "DIASPORA"):
        return "Diaspora / " + str(place)
    return str(county)


def composition(first, total):
    # Proportional retention if valid ballots decline. No extra churn assumed.
    n = sum(first)
    return np.append(np.asarray(first) / max(n, total), max(total - n, 0) / total)


def fit(x, y):
    """Bounded ridge toward 50%. Solve the 12-variable convex problem."""
    gram = x.T @ x + PENALTY * np.eye(x.shape[1])
    rhs = x.T @ y + PENALTY * 0.5
    beta = np.clip(np.linalg.solve(gram, rhs), 0, 1)
    for _ in range(3000):
        old = beta.copy()
        for j in range(len(beta)):
            v = beta[j] + (rhs[j] - gram[j] @ beta) / gram[j, j]
            beta[j] = min(1., max(0., v))
        if np.max(np.abs(beta - old)) < 1e-8:
            return beta
    raise ArithmeticError("Optimizarea nu a atins toleranța cerută")


def evaluate(rows):
    by_area = defaultdict(list)
    predictions, excluded, coefficients = [], [], []
    for row in rows:
        identity = {k: row[k] for k in KEYS}
        try:
            first, second = station_inputs(row)
        except ValueError as exc:
            excluded.append({**identity, "Motiv": str(exc)})
            continue
        area = region(row["Județ"], row["Localitate"])
        n = sum(second)
        by_area[area].append((station_seed(identity.values(), 2025), identity,
                              composition(first, n), second[0] / n, n))

    for area, stations in sorted(by_area.items()):
        if len(stations) < MIN_REGION:
            excluded.extend({**s[1], "Motiv": "Sub 60 de secții eligibile în regiune"} for s in stations)
            continue
        stations.sort(key=lambda s: s[0])
        x = np.stack([s[2] for s in stations])
        y = np.array([s[3] for s in stations])
        labels = np.arange(len(stations)) % 5
        for fold in range(5):
            test = labels == fold
            cal = labels == (fold + 1) % 5
            train = ~(test | cal)
            beta = fit(x[train], y[train])
            errors = np.abs(y[cal] - x[cal] @ beta)
            radius = np.sort(errors)[int(np.ceil((len(errors) + 1) * .9)) - 1]
            baseline = float(y[train].mean())
            local = defaultdict(list)
            for i in np.flatnonzero(train):
                local[stations[i][1]["Localitate"]].append(y[i])
            for group, value, mass in zip(GROUPS, beta, x[train].sum(axis=0)):
                coefficients.append({"Regiune": area, "Lot test": fold + 1, "Grup": group,
                                     "Coeficient GS (%)": 100 * value if mass else None,
                                     "Pondere medie T1 și intrări (%)": 100 * mass / train.sum()})
            for i in np.flatnonzero(test):
                _, identity, features, actual, total = stations[i]
                pred = float(features @ beta)
                peers = local[identity["Localitate"]]
                ref = float(np.mean(peers)) if len(peers) >= 3 else None
                predictions.append({
                    **identity, "Regiune": area, "Lot test": fold + 1, "Valabile T2": total,
                    "GS observat (%)": 100 * actual, "GS estimat (%)": 100 * pred,
                    "ND observat (%)": 100 * (1 - actual), "ND estimat (%)": 100 * (1 - pred),
                    "Limită GS jos (%)": 100 * max(0., pred - radius),
                    "Limită GS sus (%)": 100 * min(1., pred + radius),
                    "Abatere GS (pp)": 100 * (actual - pred),
                    "Eroare absolută (pp)": 100 * abs(actual - pred),
                    "Eroare reper regional (pp)": 100 * abs(actual - baseline),
                    "În afara intervalului": bool(abs(actual - pred) > radius + 1e-12),
                    "Secții locale antrenare": len(peers),
                    "GS local (%)": None if ref is None else 100 * ref,
                    "Abatere GS locală (pp)": None if ref is None else 100 * (actual - ref),
                })
    return predictions, excluded, coefficients
