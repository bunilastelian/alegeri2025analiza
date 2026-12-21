"""Conditional scenarios for Romanian presidential runoffs. No individual inference."""
import hashlib
import json

import numpy as np

from electoral_audit import NAMES, number

GROUPS = (*NAMES, "Intrări în T2")
DEFAULT = (90, *([50] * (len(NAMES) - 2)), 10, 50)
T1_COLS = ("GS_voturi_t1", *(n + "-voturi" for n in NAMES[1:-1]), "ND_voturi_t1")
T2_COLS = ("GS_voturi_t2", "ND_voturi_t2")


def station_inputs(row):
    """Require integer counts, reconciled candidates and feasible ballot counts."""
    groups = []
    for t, cols in enumerate((T1_COLS, T2_COLS), 1):
        votes = [number(row.get(c)) for c in cols]
        valid, null, turnout = (number(row.get(f"{field}_t{t}"))
                                for field in ("voturi_valabile", "voturi_nule", "prezenta"))
        if None in (*votes, valid, null, turnout):
            raise ValueError(f"T{t} · valori lipsă sau invalide")
        if valid == 0:
            raise ValueError(f"T{t} · fără voturi valabile")
        if sum(votes) != valid:
            raise ValueError(f"T{t} · suma candidaților diferă de voturile valabile")
        if valid + null > turnout:
            raise ValueError(f"T{t} · buletinele depășesc prezența")
        if valid >= 10**9:
            raise ValueError(f"T{t} · total peste limita simulatorului")
        groups.append(votes)
    return groups


def station_seed(identifier, seed):
    # Stable when a county filter or CSV row order changes.
    payload = json.dumps([int(seed), *map(str, identifier)], ensure_ascii=False)
    return int.from_bytes(hashlib.blake2b(payload.encode(), digest_size=16).digest(), "big")


def simulate(first, second, rates=DEFAULT, turnover=0, draws=1000, seed=2025):
    """Sample continuing valid voters uniformly, then independent votes by cohort."""
    if len(first) != len(NAMES) or len(second) != 2 or len(rates) != len(GROUPS):
        raise ValueError("Dimensiuni incorecte")
    if any(number(x) is None for x in (*first, *second)):
        raise ValueError("Voturi invalide")
    first = np.asarray(first, dtype=np.int64)
    n1, n2 = int(first.sum()), int(sum(second))
    if not 0 < min(n1, n2) <= max(n1, n2) < 10**9:
        raise ValueError("Totaluri invalide")
    if not isinstance(draws, int) or not 1 <= draws <= 100000:
        raise ValueError("Număr de simulări invalid")
    if not 0 <= turnover <= 100 or not all(0 <= p <= 100 for p in rates):
        raise ValueError("Procente în afara intervalului 0–100")
    p = np.asarray(rates, dtype=float) / 100
    retained = round(min(n1, n2) * (100 - turnover) / 100)
    entrants = n2 - retained
    rng = np.random.default_rng(seed)
    if retained == n1:
        counts = first
    elif retained == 0:
        counts = np.zeros_like(first)
    else:
        counts = rng.multivariate_hypergeometric(first, retained, size=draws)
    gs = rng.binomial(counts, p[:-1], size=(draws, len(first))).sum(axis=1)
    gs += rng.binomial(entrants, p[-1], size=draws)
    # Exact expectation, avoiding random noise in the displayed difference.
    weights = np.append(first * (retained / n1), entrants)
    expected = float(weights @ p)
    lo, hi = np.quantile(gs, [0.025, 0.975], method="inverted_cdf").astype(int)
    return {
        "Valabile T1": n1, "Valabile T2": n2, "Continuitate": retained, "Intrări": entrants,
        "GS observat": int(second[0]), "GS estimat": expected, "GS minim 95%": int(lo),
        "GS maxim 95%": int(hi), "ND observat": int(second[1]), "ND estimat": n2 - expected,
        "ND minim 95%": n2 - int(hi), "ND maxim 95%": n2 - int(lo),
        "Diferență GS (pp)": 100 * (second[0] - expected) / n2,
        "În afara intervalului": bool(second[0] < lo or second[0] > hi),
    }, weights
