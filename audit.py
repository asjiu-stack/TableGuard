"""Audit numeric consistency in an invoice CSV using decimal arithmetic."""
import argparse
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN
from pathlib import Path

FIELDS = ("qty", "price", "discount", "net", "tax", "total")


def audit_row(row, rate=Decimal("0.10"), tolerance=Decimal("0.025")):
    try:
        v = {key: Decimal(str(row[key])) for key in FIELDS}
        if not all(value.is_finite() for value in v.values()):
            raise ValueError("Non-finite number")
        if v["qty"] <= 0 or v["price"] < 0 or not 0 <= v["discount"] <= 100:
            raise ValueError("Invalid quantity, price or discount")
        cents = lambda x: x.quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)
        expected = {
            "net": cents(v["qty"] * v["price"] * (1 - v["discount"] / 100)),
            "tax": cents(v["net"] * rate),
            "total": cents(v["net"] + v["tax"]),
        }
        return [key for key, value in expected.items() if abs(v[key] - value) > tolerance]
    except (KeyError, InvalidOperation, ValueError):
        return ["invalid_numeric_input"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("--tax-rate", type=Decimal, default=Decimal("0.10"))
    parser.add_argument("--tolerance", type=Decimal, default=Decimal("0.025"))
    args = parser.parse_args()
    if not args.tax_rate.is_finite() or not args.tolerance.is_finite() or args.tax_rate < 0 or args.tolerance < 0:
        parser.error("Rate and tolerance must be finite and nonnegative")
    with args.csv_file.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            parser.error("CSV must contain: " + ", ".join(FIELDS))
        writer = csv.writer(__import__("sys").stdout)
        writer.writerow(["row", "flags"])
        for number, row in enumerate(reader, start=2):
            flags = audit_row(row, args.tax_rate, args.tolerance)
            if flags:
                writer.writerow([number, "|".join(flags)])


if __name__ == "__main__":
    main()
