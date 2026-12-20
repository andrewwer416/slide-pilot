import unittest

import pypdfium2 as pdfium

from page_evidence import literal_span
from tests.test_connector_evidence import pdf_fixture


def pdf(content):
    stream = content.encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1000 600] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"endstream",
    ]
    data = b"%PDF-1.4\n"
    ofs = []
    for n, body in enumerate(objects, 1):
        ofs.append(len(data))
        data += b"%d 0 obj\n" % n + body + b"\nendobj\n"
    trailer = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(b"%010d 00000 n \n" % position for position in ofs)
    return data + b"trailer << /Root 1 0 R /Size 6 >>\nstartxref\n%d\n%%%%EOF" % trailer


def columns(values):
    return pdf(
        "0 0 0 rg\n"
        + "\n".join(
            f"BT /F1 20 Tf {25 + i * 125} 290 Td ({v}) Tj ET"
            for i, v in enumerate(values)
        )
        + "\n"
    )


def matches(raw, label, page=1):
    found = []
    with pdfium.PdfDocument(raw) as doc:
        sheet = doc[page - 1]
        text = sheet.get_textpage()
        search = text.search(label, match_whole_word=True)
        while hit := search.get_next():
            i, n = hit
            if literal_span(text, i, n, label):
                found.append(int(text.get_charbox(i)[0] // 125))
    return found


class LiteralSpanTests(unittest.TestCase):
    def test_words(self):
        for word in ("One", "One".lower(), "Two", "Three", "Four", "Decoy"):
            with self.subTest(word=word):
                self.assertEqual(len(matches(pdf_fixture(), word)), 1)

    def test_amounts(self):
        for values, expected in [
            (
                ["1.5", "1%", "1,000", "Q1", "01", "1", "$1", "1.0"],
                {"1": [5], "1.5": [0], "1%": [1], "$1": [6], "0": [], "1,000": [2]},
            ),
            (
                ["$1.05", "$1.5", "5.1", "5.10", "$5", "$5.00", "5%", "5"],
                {"5": [7], "5.1": [2], "$5": [4], "$1": []},
            ),
            (
                ["-5", "+5", "5.", "5,", "1:05", ".5", "5/8", "A-5"],
                {"5": [2, 3], "-5": [0], "+5": [1], "05": [], "1:05": [4]},
            ),
        ]:
            raw = columns(values)
            for name, positions in expected.items():
                with self.subTest(name=name):
                    self.assertEqual(matches(raw, name), positions)

    def test_identifiers(self):
        raw = columns(["A-10", "A-1", "A.1", "A 1", "A", "A1", "A_1", "a-1"])
        for name, positions in [
            ("A", [3, 4]),
            ("1", [3]),
            ("A-1", [1, 7]),
            ("A.1", [2]),
            ("A1", [5]),
            ("A_1", [6]),
            ("A 1", [3]),
        ]:
            with self.subTest(name=name):
                self.assertEqual(matches(raw, name), positions)
        raw = columns(["C++", "C", "A/1", "A:1", "A", "O'Neil", "Q4", "1"])
        for name, positions in [
            ("C", [1]),
            ("A", [4]),
            ("1", [7]),
            ("Neil", []),
            ("C++", [0]),
        ]:
            with self.subTest(name=name):
                self.assertEqual(matches(raw, name), positions)

    def test_disjoint(self):
        raw = columns(["A B", "C", "D", "E", "F", "G", "H", "I"])
        for name, positions in [("B C", []), ("C D", []), ("B C D", []), ("A B", [0])]:
            with self.subTest(name=name):
                self.assertEqual(matches(raw, name), positions)
        self.assertEqual(matches(pdf_fixture(), "One Two"), [])

    def test_bounds_and_wrong_text(self):
        with pdfium.PdfDocument(pdf_fixture()) as doc:
            page = doc[0]
            text = page.get_textpage()
            for i, n, label in [
                (-1, 1, "x"),
                (0, -1, "x"),
                (0, 0, ""),
                (0, 257, "x"),
                (0, 3, "Onx"),
                (0, 3, "O"),
                (0, 2, "On"),
                (1000, 3, "One"),
            ]:
                self.assertFalse(literal_span(text, i, n, label))


if __name__ == "__main__":
    unittest.main(verbosity=2)
