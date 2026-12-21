"""Administrative concentration and overlap of station-level checks."""
from collections import Counter, defaultdict
from math import comb

import numpy as np

from regional_model import KEYS

FLAG = "În afara intervalului"
RAW = ("precinct_nr", "precinct_county_name", "uat_name", "precinct_name")
STRICT = {"E01", "E02", "E03", "E04", "E05", "R6", "R7"}


def audit_index(identities, report):
    index = defaultdict(dict)
    for check in report["details"]:
        code = check["Cod"]
        if code not in STRICT and code != "J":
            continue
        identity = identities[check["Rând CSV"] - 2]
        if code in ("R6", "R7"):
            code = "R6/R7"
        index[identity][code] = check["Diferență"]
    return dict(index)


def distribution(strata, sample):
    """Fixed margins in each region and test fold. Return mean and count PMF."""
    pmf = np.array([1.0])
    expected = 0.
    for key, size in sample.items():
        total, flags = strata[key]
        expected += size * flags / total
        denom = comb(total, size)
        local = [comb(flags, k) * comb(total - flags, size - k) / denom
                 for k in range(min(size, flags) + 1)]
        pmf = np.convolve(pmf, local)
    return expected, pmf


def holm(rows):
    ordered = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    last = 0.
    for i, row in enumerate(ordered):
        last = min(1., max(last, row["p"] * (len(ordered) - i)))
        row["p Holm"] = last


def stratum(row, by_size):
    key = (row["Regiune"], row["Lot test"])
    if by_size:
        return (*key, sum(int(row["Valabile T2"]) >= n for n in (100, 250, 500, 1000)))
    return key


def analyse(predictions, checks, by_size=False):
    strata = defaultdict(lambda: [0, 0])
    places, regions = defaultdict(list), defaultdict(list)
    detailed = []
    for row in predictions:
        identity = tuple(row[k] for k in KEYS)
        codes = [index.get(identity, {}) for index in checks]
        strict = any(STRICT.intersection(data) or "R6/R7" in data for data in codes)
        note = any("J" in data for data in codes)
        area = row["Regiune"]
        cell = strata[stratum(row, by_size)]
        cell[0] += 1
        cell[1] += int(row[FLAG])
        fields = {f"Control T{t}": ", ".join(f"{k} ({v:+d})" for k, v in data.items())
                  for t, data in enumerate(codes, 1)}
        item = {**row, **fields, "Control aritmetic": bool(strict), "Rubrica J": note}
        detailed.append(item)
        regions[area].append(item)
        if not area.startswith("Diaspora / "):
            places[area, row["Localitate"]].append(item)

    def assess(group):
        sample = Counter(stratum(r, by_size) for r in group)
        expected, dist = distribution(strata, sample)
        count = sum(int(r[FLAG]) for r in group)
        return {"Secții": len(group), "Depășiri": count, "Așteptate": expected,
                "p": min(1., float(dist[count:].sum()))}

    def describe(group):
        hits = [r for r in group if r[FLAG]]
        return {"Secții": len(group), "Depășiri": len(hits), "Procent": 100 * len(hits) / len(group),
                "GS peste": sum(r["Abatere GS (pp)"] > 0 for r in hits),
                "GS sub": sum(r["Abatere GS (pp)"] < 0 for r in hits),
                "Controale aritmetice semnalate": sum(r["Control aritmetic"] for r in group),
                "Suprapuneri": sum(r["Control aritmetic"] for r in hits),
                "Doar J și depășire": sum(r["Rubrica J"] and not r["Control aritmetic"] for r in hits)}

    local = []
    for (area, place), group in places.items():
        item = {"Regiune": area, "Localitate": place, **describe(group),
                "Așteptate": None, "p": None, "p Holm": None}
        if len(group) >= 5:
            item.update(assess(group))
        local.append(item)
    holm(local)
    local.sort(key=lambda r: (r["p"] is None, r["p"], -r["Depășiri"]))
    overlap = [r for r in detailed if r[FLAG] and (r["Control aritmetic"] or r["Rubrica J"])]
    overlap.sort(key=lambda r: (not r["Control aritmetic"], -r["Eroare absolută (pp)"]))
    summaries = [{"Regiune": area, **describe(group)} for area, group in regions.items()]
    tests = [{"Grup": label, **assess([r for r in detailed if r[label]])}
             for label in ("Control aritmetic", "Rubrica J")]
    holm(tests)
    return {"suprapuneri": overlap, "localitati": local, "regiuni_audit": summaries,
            "teste_suprapunere": tests}


def compare(predictions, checks):
    base = analyse(predictions, checks)
    sensitivity = analyse(predictions, checks, by_size=True)
    for name in ("localitati", "teste_suprapunere"):
        def identity(row):
            return (row.get("Regiune"), row.get("Localitate"), row.get("Grup"))
        lookup = {identity(r): r for r in sensitivity[name]}
        for row in base[name]:
            other = lookup[identity(row)]
            row["Așteptate după mărime"] = other["Așteptate"]
            row["p Holm după mărime"] = other["p Holm"]
    return base
