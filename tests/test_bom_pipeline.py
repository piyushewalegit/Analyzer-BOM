"""Unit tests for BOM normalization, stacked cell splitting, and table classification."""

from __future__ import annotations

import unittest

from src.data_normalizer import (
    clean_nullable,
    clean_ocr_quantity,
    is_deleted_row,
    normalize_quantity,
    resolve_ditto_rows,
    split_stacked_cell,
    strip_ocr_junk,
)
from src.table_detector import CandidateTable, is_bom_table


class TestDataNormalizer(unittest.TestCase):
    def test_clean_nullable(self) -> None:
        self.assertIsNone(clean_nullable("-"))
        self.assertIsNone(clean_nullable("  N/A "))
        self.assertIsNone(clean_nullable(""))
        self.assertEqual(clean_nullable("  S275JR  "), "S275JR")

    def test_normalize_quantity(self) -> None:
        extra: dict = {}
        self.assertEqual(normalize_quantity("2,5", extra), 2.5)
        self.assertEqual(normalize_quantity("AR", {}), "AR")
        self.assertEqual(normalize_quantity("REF", {}), "REF")
        self.assertIsNone(normalize_quantity("-", {}))

        extra_set: dict = {}
        self.assertEqual(normalize_quantity("1 SET", extra_set), 1)
        self.assertEqual(extra_set.get("unit"), "SET")

    def test_is_deleted_row(self) -> None:
        self.assertTrue(is_deleted_row("15", None, "DELETED AT REV B", None, None))
        self.assertTrue(is_deleted_row("21", None, "(deleted)", None, None))
        self.assertTrue(is_deleted_row("150", None, "not used", None, None))
        self.assertTrue(is_deleted_row("9", None, "CANCELLED", None, None))
        self.assertFalse(is_deleted_row("1", "KMW-200-001", "BASE PLATE", "S275JR", 1))

    def test_resolve_ditto_rows(self) -> None:
        rows = [
            {"item": "1", "part_number": "P-1", "description": "BRACKET", "material": "MS", "quantity": 1, "extra": {}},
            {"item": "2", "part_number": "P-2", "description": "GUSSET", "material": '"', "quantity": 2, "extra": {}},
            {"item": "3", "part_number": "P-3", "description": "PLATE", "material": "-DO-", "quantity": 1, "extra": {}},
        ]
        resolve_ditto_rows(rows)
        self.assertEqual(rows[1]["material"], "MS")
        self.assertEqual(rows[2]["material"], "MS")

    def test_split_stacked_cell(self) -> None:
        desc, part = split_stacked_cell("motor base\nMB-100", prefer_split=True)
        self.assertEqual(desc, "motor base")
        self.assertEqual(part, "MB-100")

    def test_ocr_ditto_and_unit_preservation(self) -> None:
        self.assertEqual(strip_ocr_junk('"'), '"')
        self.assertEqual(strip_ocr_junk("S355J2 ;"), "S355J2")
        self.assertEqual(strip_ocr_junk("$355J2"), "S355J2")
        self.assertEqual(strip_ocr_junk("SLEEVE @30x20"), "SLEEVE Ø30x20")
        self.assertEqual(clean_ocr_quantity("1 SET"), "1 SET")
        self.assertEqual(clean_ocr_quantity('"'), '"')


class TestTableClassifier(unittest.TestCase):
    def test_accepts_bom_table(self) -> None:
        tbl = CandidateTable(
            bbox=(0, 0, 500, 100),
            rows=[
                ["ITEM", "QTY", "PART NO.", "DESCRIPTION", "MATERIAL"],
                ["1", "2", "KMW-001", "BASE PLATE", "S275JR"],
            ],
            source="vector_ruled",
        )
        self.assertTrue(is_bom_table(tbl))

    def test_rejects_hole_weld_and_revision_tables(self) -> None:
        hole = CandidateTable(
            bbox=(0, 0, 300, 100),
            rows=[["HOLE", "X", "Y", "SIZE", "DEPTH", "QTY"], ["A1", "40", "40", "Ø18", "THRU", "1"]],
            source="vector_ruled",
            title="HOLE TABLE",
        )
        weld = CandidateTable(
            bbox=(0, 0, 300, 100),
            rows=[["WELD", "TYPE", "SIZE", "LENGTH", "QTY"], ["W1", "FILLET", "a5", "150", "8"]],
            source="vector_ruled",
            title="WELD TABLE",
        )
        rev = CandidateTable(
            bbox=(0, 0, 300, 100),
            rows=[["REV", "DESCRIPTION", "DATE", "APPD"], ["A", "FIRST ISSUE", "2026-07-02", "RK"]],
            source="vector_ruled",
        )
        self.assertFalse(is_bom_table(hole))
        self.assertFalse(is_bom_table(weld))
        self.assertFalse(is_bom_table(rev))


if __name__ == "__main__":
    unittest.main()
