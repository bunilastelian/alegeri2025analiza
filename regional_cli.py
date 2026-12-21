"""Run the same regional validation without Streamlit, from raw AEP CSVs."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

from concentration import compare, audit_index
from electoral_audit import NAMES, audit
from regional_model import KEYS, evaluate
from transfer_model import T1_COLS, T2_COLS

RAW_KEYS = ("precinct_nr", "precinct_county_name", "uat_name", "precinct_name")


def read_round(path, turn):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        cols = reader.fieldnames or []
        if len(set(cols)) != len(cols) or not set((*RAW_KEYS, "b", "c", "d")).issubset(cols):
            raise ValueError(f"T{turn} — antet duplicat sau incomplet")
        rows = list(reader)
    report = audit(rows, cols, turn)
    if report["unknown"] or report["absent"]:
        raise ValueError(f"T{turn} — verifică antetele candidaților")
    print(f"T{turn} · {len(rows)} · etape", dict(Counter(r.get("report_stage_code") for r in rows)))
    print("Observații de control", dict(Counter(x["Cod"] for x in report["details"])))
    index = {}
    for row in rows:
        identity = tuple(row[k] for k in RAW_KEYS)
        if not all(identity) or identity in index:
            raise ValueError(f"T{turn} — cheie incompletă sau duplicată {identity}")
        names = NAMES if turn == 1 else (NAMES[0], NAMES[-1])
        fields = T1_COLS if turn == 1 else T2_COLS
        item = {col: row[report["headers"][name]] for col, name in zip(fields, names)}
        for src, dst in zip("bcd", ("prezenta", "voturi_valabile", "voturi_nule")):
            item[f"{dst}_t{turn}"] = row[src]
        index[identity] = item
    return index, audit_index(list(index), report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tur1", type=Path)
    parser.add_argument("tur2", type=Path)
    parser.add_argument("output", type=Path, help="Director nou pentru rezultate")
    args = parser.parse_args()
    (first, t1), (second, t2) = read_round(args.tur1, 1), read_round(args.tur2, 2)
    common = first.keys() & second.keys()
    rows = ({**dict(zip(KEYS, key)), **first[key], **second[key]} for key in sorted(common))
    predictions, excluded, coefficients = evaluate(rows)
    unmatched = [{**dict(zip(KEYS, k)), "Tur": 1 if k in first else 2}
                 for k in sorted(first.keys() ^ second.keys())]
    print(f"{len(common)} perechi exacte · {len(excluded)} excluse · {len(predictions)} evaluate")
    if predictions:
        for field in ("Eroare absolută (pp)", "Eroare reper regional (pp)"):
            print(field, round(mean(r[field] for r in predictions), 4))
        print("În afara intervalului", sum(r["În afara intervalului"] for r in predictions))
    extra = compare(predictions, (t1, t2))
    print("Teste de suprapunere", extra["teste_suprapunere"])
    args.output.mkdir(parents=True, exist_ok=False)
    for name, records in (("estimari", predictions), ("excluderi", excluded),
                          ("coeficienti", coefficients), ("nepotriviri", unmatched), *extra.items()):
        if records:
            with (args.output / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)


if __name__ == "__main__":
    main()
