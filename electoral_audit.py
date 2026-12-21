"""Arithmetic checks for the 2025 Romanian presidential election CSVs."""
from collections import Counter
from decimal import Decimal, InvalidOperation
import re
import unicodedata

SOURCE = "https://tm.prefectura.mai.gov.ro/wp-content/uploads/sites/22/2025/04/Corelatii-din-procesul-verbal.pdf"
NAMES = (
    "GEORGE-NICOLAE SIMION", "GEORGE-CRIN-LAURENȚIU ANTONESCU",
    "ELENA-VALERICA LASCONI", "CRISTIAN-VASILE TERHEȘ", "MARCELA-LAVINIA ȘANDRU",
    "VICTOR-VIOREL PONTA", "SEBASTIAN-CONSTANTIN POPESCU", "SILVIU PREDOIU",
    "JOHN-ION BANU-MUSCEL", "PETRU-DANIEL FUNERIU", "NICUȘOR-DANIEL DAN",
)
FIELDS = ("a", "b", "b1", "b2", "b3", "c", "d", "e", "f")
RULES = {
    "E01": "a ≥ b1", "E02": "b1 + b2 + b3 = b", "E03": "c + d ≤ b",
    "E04": "Σ voturi candidați = c", "E05": "c + d + f ≤ e",
    "R6": "b + f = e", "R7": "b − (c + d) = e − (c + d + f)",
}


def key(name):
    return re.sub("[^A-Z0-9]", "", unicodedata.normalize("NFD", name.upper()))


def number(value):
    try:
        n = Decimal(str(value))
        if n.is_finite() and 0 <= n <= 10**12 and n == n.to_integral_value():
            return int(n)
    except InvalidOperation:
        pass
    return None


def audit(rows, columns, turn):
    if turn not in (1, 2):
        raise ValueError("Tur necunoscut")
    names = NAMES if turn == 1 else (NAMES[0], NAMES[-1])
    headers = {}
    unknown = []
    expected = {key(name): name for name in names}
    for col in columns:
        if not re.search(r"-voturi(?:\.\d+)?$", col, re.I):
            continue
        name = expected.get(key(col.rsplit("-", 1)[0]))
        if not name or name in headers:
            unknown.append(col)
        else:
            headers[name] = col
    absent = [name for name in names if name not in headers]
    totals = Counter(dict.fromkeys(headers, 0))
    checked, failed = Counter(), Counter()
    details = []
    count = complete = 0
    for count, row in enumerate(rows, 1):
        a, b, b1, b2, b3, c, d, e, f = (number(row.get(k)) for k in FIELDS)
        votes = {name: number(row.get(col)) for name, col in headers.items()}
        identification = {
            "Tur": turn, "Rând CSV": count + 1,
            "Județ": row.get("precinct_county_name"), "Secție": row.get("precinct_nr"),
            "Localitate": row.get("uat_name"),
        }

        def record(code, diff, note):
            details.append({**identification, "Cod": code, "Diferență": diff, "Detalii": note})

        def check(code, diff, valid):
            checked[code] += 1
            if not valid:
                failed[code] += 1
                record(code, diff, RULES[code])

        bad = [k for k, v in zip(FIELDS, (a, b, b1, b2, b3, c, d, e, f))
               if k in row and v is None]
        bad.extend(name for name, v in votes.items() if v is None)
        if bad:
            record("DATE", None, "Valori lipsă sau invalide în " + ", ".join(bad))
        if None not in (a, b1):
            check("E01", a - b1, a >= b1)
        if None not in (b, b1, b2, b3):
            diff = b1 + b2 + b3 - b
            check("E02", diff, diff == 0)
        if None not in (b, c, d):
            check("E03", c + d - b, c + d <= b)
            if c + d < b:
                record("J", b - c - d, "Verifică explicația de la rubrica j")
        if votes and None not in votes.values():
            totals.update(votes)
            complete += 1
            if not absent and not unknown and c is not None:
                diff = sum(votes.values()) - c
                check("E04", diff, diff == 0)
        if None not in (c, d, e, f):
            check("E05", c + d + f - e, c + d + f <= e)
        if None not in (b, e, f):
            check("R6", b + f - e, b + f == e)
            if None not in (c, d):
                diff = (b - c - d) - (e - c - d - f)
                check("R7", diff, diff == 0)
    summary = [{"Cod": k, "Relație": rule, "Verificate": checked[k],
                "Abateri": failed[k], "Neverificate": count - checked[k]}
               for k, rule in RULES.items()]
    return dict(summary=summary, details=details, totals=dict(totals), complete=complete,
                count=count, absent=absent, unknown=unknown, headers=headers,
                missing=[k for k in FIELDS if k not in columns])
