"""Sector 5. Retrospective comparison of five elections, using the regional CLI output."""
import argparse
import csv
from pathlib import Path
import numpy as np

EVENTS = ("Locale 2024", "Prezidențiale 2024", "Senat 2024", "T1 2025", "T2 2025")
CODES = ("P", "PRSD", "S", "PRSD", "PRSD")
DATES = ("2024-06", "2024-11", "2024-12", "2025-05", "2025-05")
FLAG = "În afara intervalului"


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"Antet lipsă sau duplicat în {path}")
        yield from reader


def load(path, event):
    data = {}
    for row in read(path):
        if row["uat_siruta"] != "179187":
            continue
        nr = int(row["precinct_nr"])
        if nr in data or not row["precinct_name"].strip():
            raise ValueError(f"Cheie duplicată sau incompletă la {nr}")
        if row["report_type_category_code"] != CODES[event] or not row["created_at"].startswith(DATES[event]):
            raise ValueError(f"Scrutin diferit la {nr}")
        valid = int(row["e" if event == 2 else "c"])
        votes = {k[:-7]: int(v) for k, v in row.items() if k.endswith("-voturi")}
        if valid <= 0 or min(votes.values()) < 0 or sum(votes.values()) != valid:
            raise ValueError(f"Voturi nereconciliate la {nr}")
        if int(row["a"]) <= 0 or int(row["b"]) < valid:
            raise ValueError(f"Prezență incompatibilă la {nr}")
        if event >= 3 and len(votes) != (11 if event == 3 else 2):
            raise ValueError("Verifică ordinea tururilor din 2025")
        data[nr] = dict(site=row["precinct_name"], votes=votes, valid=valid,
                        registered=int(row["a"]), turnout=int(row["b"]))
    if not data:
        raise ValueError(f"Sectorul 5 lipsește din {path}")
    return data


def aggregate(data, ids):
    if not ids:
        raise ValueError("Grup fără secții")
    total = sum(data[i]["valid"] for i in ids)
    rates = {name: 100 * sum(data[i]["votes"][name] for i in ids) / total
             for name in data[ids[0]]["votes"]}
    rates["Prezență"] = 100 * sum(data[i]["turnout"] for i in ids) / sum(data[i]["registered"] for i in ids)
    return rates


def heldout(x, y, sites, penalty):
    # Hold out the entire venue, including all its polling stations.
    predictions = np.empty(len(y))
    for site in sorted(set(sites)):
        test = sites == site
        train = ~test
        if not train.any():
            raise ValueError("Sunt necesare cel puțin două sedii")
        center = x[train].mean(axis=0)
        z = x[train] - center
        y0 = y[train].mean()
        coef = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y[train] - y0))
        predictions[test] = y0 + (x[test] - center) @ coef
    return np.clip(predictions, 0, 1)


def analyse(data, estimates):
    flags = {}
    for row in estimates:
        if row["Localitate"] != "BUCUREŞTI SECTORUL 5":
            continue
        i = int(row["cod_secție"])
        if i in flags or row[FLAG] not in ("True", "False") or row["Secție"] != data[4][i]["site"]:
            raise ValueError(f"Identitate sau marcaj invalid la {i}")
        observed = 100 * data[4][i]["votes"]["GEORGE-NICOLAE SIMION"] / data[4][i]["valid"]
        if abs(observed - float(row["GS observat (%)"])) > 1e-6:
            raise ValueError(f"Rezultatul din T2 nu corespunde la {i}")
        flags[i] = row[FLAG] == "True"
    if not flags or any(set(t) != set(flags) for t in data):
        raise ValueError("Listele numerelor secțiilor diferă")
    strict = [i for i in sorted(flags) if len({t[i]["site"] for t in data}) == 1]
    summaries = []
    for mode, ids in (("Sediu identic", strict), ("Doar număr", sorted(flags))):
        for event, t in zip(EVENTS, data):
            yes, no = [[i for i in ids if flags[i] == flag] for flag in (True, False)]
            a, b = aggregate(t, yes), aggregate(t, no)
            for name in a:
                summaries.append(dict(Asociere=mode, Scrutin=event, Indicator=name,
                                      N1=len(yes), N2=len(no), Semnalate=a[name],
                                      Restul=b[name], Diferenta_pp=a[name]-b[name]))
    sites = np.array([data[4][i]["site"] for i in strict])
    y = np.array([data[4][i]["votes"]["GEORGE-NICOLAE SIMION"] / data[4][i]["valid"] for i in strict])
    blocks = []
    for t in data[:4]:
        blocks.append(np.array([[v / t[i]["valid"] for v in t[i]["votes"].values()] +
                                [t[i]["turnout"] / t[i]["registered"]] for i in strict]))
    base = np.column_stack((blocks[3], [data[3][i]["valid"] / data[4][i]["valid"] for i in strict]))
    full = np.column_stack([base, *blocks[:3]])
    scores = []
    detail = {i: {"Nr": i, "Sediu": data[4][i]["site"], "Semnal": flags[i],
                  "Sediu identic": i in strict, "Sediu 2024": data[0][i]["site"]} for i in sorted(flags)}
    for penalty in (0.01, 0.1, 1.0):
        for name, x in (("2025", base), ("2025 + 2024", full)):
            pred = heldout(x, y, sites, penalty)
            scores.append(dict(Model=name, Regularizare=penalty, Sectii=len(y), Sedii=len(set(sites)),
                               MAE_pp=float(100 * np.mean(abs(y-pred)))))
            if penalty == .1:
                for i, value, actual in zip(strict, pred, y):
                    detail[i]["GS T2 (%)"] = actual * 100
                    detail[i]["Estimat " + name] = value * 100
    return {"comparatie": summaries, "validare_sedii": scores, "sectii": list(detail.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("locale", "prezidentiale", "senat", "tur1", "tur2", "estimari", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    data = [load(p, j) for j, p in enumerate((args.locale, args.prezidentiale, args.senat, args.tur1, args.tur2))]
    tables = analyse(data, read(args.estimari))
    args.output.mkdir(parents=True, exist_ok=False)
    for name, records in tables.items():
        fields = list(dict.fromkeys(k for row in records for k in row))
        with (args.output / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
