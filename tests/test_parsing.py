import pytest

from conftest import service_module

parsing = service_module("ingestion", "parsing")
ocr = service_module("ingestion", "ocr")


@pytest.mark.parametrize("line,expected", [
    ("GENERAL EXCLUSIONS", True),
    ("SECTION II - LIABILITY TO THIRD PARTIES", True),
    ("General Exclusions", True),
    ("Deductible:", False),                       # a defined term, not a section
    ("The Company shall not be liable.", False),  # a sentence
    ("12", False),
    ("WE/US/OUR:", False),                        # single upper-case token: a defined term
    ("Geographical coverage:", False),            # weak keyword + colon: a label
    ("General Exclusions:", True),                # strong keyword + colon
    ("5) Delayed Departure:", True),
    ("22) 24 Hour Personal Accident Insurance:", True),
    ("Exclusions - - Baggage Loss (Airline only): What It Does Not Cover?", True),
    ("PKR PKR PKR", False),                       # repeated table header
    # OCR line break inside a numbered list item: a sentence, not a heading
    ("1. The Insured confirms that the premium has been paid", False),
    ("3. It is also understood and agreed that for policy issued", False),
    ("2. Emergency Accidental Medical Hospitalization (reimbursement only)", True),
    ("3. Total loss of checked - in baggage", True),
])
def test_is_heading(line, expected):
    assert parsing.is_heading(line) is expected


def test_clean_page_drops_watermark_page_numbers_and_headers():
    text = ("Benefits\n\nThe Company will pay for\nmedical ex-\npenses.\n\nPage 3 of 9\n\n"
            "This PDF document was edited with Icecream PDF Editor. Upgrade to PRO to remove watermark.")
    paras = parsing.clean_page(text, drop=set())
    joined = " ".join(paras)
    assert "medical expenses" in joined           # de-hyphenated and re-joined
    assert "Icecream" not in joined and "Page 3" not in joined


def test_non_latin_paragraphs_are_dropped():
    assert parsing.is_latin_text("The policy covers theft of contents.")
    assert not parsing.is_latin_text("ہمیب پ ایسیل ےک قلعتماکشپ ات اینپ اکشیت وہ وت")


def test_doc_type_mapping():
    assert parsing.doc_type_from_name("Motor-Insurance-Policy-Wording.pdf") == "motor"
    assert parsing.doc_type_from_name("Domestic-Air-Travel-Policy-Wording.pdf") == "travel_domestic"
    assert parsing.doc_type_from_name("Policy-Wording-ScheduleEx.-Countries.pdf") == "travel_international"


@pytest.mark.parametrize("name,content,reason", [
    ("empty.pdf", b"", "empty_file"),
    ("fake.pdf", b"this is not a pdf at all", "corrupt_pdf"),
    ("virus.exe", b"MZ....", "unsupported_type"),
])
def test_invalid_documents_raise_typed_errors(tmp_path, name, content, reason):
    p = tmp_path / name
    p.write_bytes(content)
    with pytest.raises(parsing.DocumentParseError) as err:
        parsing.parse_document(p)
    assert err.value.reason == reason


def test_text_document_sections(tmp_path):
    p = tmp_path / "home-policy.txt"
    p.write_text("DEFINITIONS\n\nHome means the building.\n\nGENERAL EXCLUSIONS\n\nWar is excluded.", encoding="utf-8")
    doc = parsing.parse_document(p)
    sections = [b.section for b in doc.blocks]
    assert sections[-1] == "General Exclusions" and "Definitions" in sections


def test_ocr_lines_to_text_rebuilds_paragraphs():
    # (x0, y0, x1, y1, text): two lines of one paragraph, a gap, then a list item
    lines = [
        (10, 10, 300, 22, "The Company will indemnify the"), (310, 11, 400, 22, "Insured"),
        (10, 25, 300, 37, "against loss by fire."),
        (10, 80, 300, 92, "(1) Theft is covered if forcible entry"),
    ]
    text = ocr.lines_to_text(lines)
    paras = text.split("\n\n")
    assert paras[0].startswith("The Company will indemnify the Insured")
    assert "against loss by fire." in paras[0]
    assert paras[1].startswith("(1) Theft")


def test_lines_to_text_joins_runs_split_mid_word():
    # pdfium splits a run at a kerning change ("as d" | "etermined", ~1.4pt gap at 8pt text);
    # a run that ends with a space or a wide gap is a real word boundary.
    runs = [
        (48.4, 243.6, 229.1, 251.2, "loss of life as d"), (230.5, 243.6, 446.9, 251.2, "etermined by a physician"),
        (10, 270, 60, 278, "Baggage"), (61.4, 270, 64, 278, ":"), (80, 270, 140, 278, "lost items"),
        (10, 285, 40, 293, "I. "), (41, 285, 120, 293, "Death of the Insured"),
    ]
    paras = ocr.lines_to_text(runs).split("\n\n")
    assert paras[0] == "loss of life as determined by a physician"
    assert paras[1].startswith("Baggage: lost items")
    assert paras[2] == "I. Death of the Insured"  # list marker starts a paragraph


def test_text_layer_pdf_extraction():
    pytest.importorskip("pypdfium2")
    from pathlib import Path

    src = sorted(Path(__file__).resolve().parents[1].joinpath("data", "raw").glob("Domestic-Air-Travel*.pdf"))
    if not src:
        pytest.skip("dataset not present")
    doc = parsing.parse_document(src[0])
    assert doc.pages == 19 and doc.ocr_pages == 0
    assert any("determined by a physician" in b.text for b in doc.blocks)
    assert all("Icecream PDF Editor" not in b.text for b in doc.blocks)


def test_truncated_pdf_is_rejected_as_corrupt():
    # A real download that was cut off at 16 KiB: valid %PDF- header, broken xref/trailer.
    pytest.importorskip("pypdfium2")
    from pathlib import Path

    with pytest.raises(parsing.DocumentParseError) as err:
        parsing.parse_document(Path(__file__).parent / "fixtures" / "truncated.pdf")
    assert err.value.reason == "corrupt_pdf"


def test_cover_title_and_section_name():
    assert parsing.is_cover_title("Loss of Laptop (Forcibly Snatch Only):", "What It Cover?")
    assert not parsing.is_cover_title("Accidental death:", "means loss of life due to an accident")
    assert parsing.section_name("Exclusions - - Baggage Loss (Airline only): What It Does Not Cover?") ==         "Exclusions - Baggage Loss (Airline only)"
    assert parsing.section_name("GENERAL EXCLUSIONS:") == "General Exclusions"
    assert parsing.section_name("SECTION III - MEDICAL EXPENCES") == "Section III - Medical Expences"
    assert parsing.section_name("SECTION II - LIABILITY TO THIRD PARTIES") == "Section II - Liability To Third Parties"


def test_two_column_page_is_read_column_by_column():
    # left column: a paragraph; right column: a bulleted list on the same baselines
    runs = []
    for i, words in enumerate(["The first step in the claim process is for the", "policyholder to notify the",
                               "Company about the loss as soon as possible."]):
        runs.append((50, 60 + 11 * i, 430, 68 + 11 * i, words))
    for i, item in enumerate(["Complete policy number", "Insured name and contact", "Place of accident"]):
        runs += [(561, 61 + 11 * i, 564, 64 + 11 * i, "- "), (566, 60 + 11 * i, 760, 68 + 11 * i, item)]
    runs += [(50, 100 + 11 * i, 430, 108 + 11 * i, "Further body text that keeps the left column going on") for i in range(4)]
    runs += [(566, 100 + 11 * i, 760, 108 + 11 * i, "Another long item in the right column") for i in range(4)]
    text = ocr.lines_to_text(runs)
    assert "notify the Company about the loss" in text.replace("\n", " ")
    assert text.index("Company about the loss") < text.index("- Complete policy number")


def test_table_with_value_column_is_not_split():
    runs = []
    for i, (label, pct) in enumerate([("Accidental Death", "100%"), ("Loss of speech", "50%"), ("Loss of one eye", "50%"),
                                      ("Loss of thumb", "17.5%"), ("Loss of index finger", "7.5%"), ("Loss of any other finger", "5%"),
                                      ("Loss of leg above knee", "50%"), ("Loss of leg below knee", "35%"), ("Loss of great toe", "5%"),
                                      ("Loss of any other toe", "3%")]):
        runs += [(50, 60 + 11 * i, 200, 68 + 11 * i, label), (450, 60 + 11 * i, 480, 68 + 11 * i, pct)]
    assert "Loss of thumb 17.5%" in ocr.lines_to_text(runs)
