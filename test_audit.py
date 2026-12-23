import unittest
from decimal import Decimal
from audit import audit_row


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(qty="2", price="100", discount="10", net="180", tax="18", total="198")

    def test_valid(self):
        self.assertEqual(audit_row(self.row), [])

    def test_wrong_total(self):
        self.row["total"] = "199"
        self.assertEqual(audit_row(self.row), ["total"])

    def test_wrong_net(self):
        self.row["net"] = "170"
        self.assertIn("net", audit_row(self.row))

    def test_invalid_number(self):
        self.row["price"] = "NaN"
        self.assertEqual(audit_row(self.row), ["invalid_numeric_input"])

    def test_custom_tax(self):
        self.row.update(tax="9", total="189")
        self.assertEqual(audit_row(self.row, Decimal("0.05")), [])


if __name__ == "__main__":
    unittest.main()
