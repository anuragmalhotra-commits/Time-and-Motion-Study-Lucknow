"""Tests for filename parsing and personal ID masking."""
from pathlib import Path

from tmbench.naming import mask_id_number, parse_filename


def test_mask_id_number_keeps_last_four_digits():
    assert mask_id_number("926158701424") == "****1424"
    assert mask_id_number("9261 5870 1424") == "****1424"
    assert mask_id_number("1234") == "1234"


def test_parse_filename_masks_aadhaar_and_keeps_distinct():
    p1 = Path("Without_glasses_main__7th_dec/T0- Ishrat Jahan - adhar no- 926158701424.mp4")
    p2 = Path("Without_glasses_main__7th_dec/T0- Ishrat Jahan - adhar no- 926158709999.mp4")

    m1 = parse_filename(p1.stem, full_path=p1)
    m2 = parse_filename(p2.stem, full_path=p2)

    assert "926158701424" not in m1["artisan_id"]
    assert m1["artisan_id"] == "Ishrat Jahan (****1424)"
    assert m2["artisan_id"] == "Ishrat Jahan (****9999)"
    assert m1["artisan_id"] != m2["artisan_id"]
    assert m1["condition"] == "Without glasses"
    assert m1["visit"] == "Visit 1"
    assert m1["motif"] == "Flower Motif"


def test_parse_filename_structured_masks_numeric_id():
    m = parse_filename("926158701424_V2_G_B")
    assert m["artisan_id"] == "****1424"
    assert m["visit"] == "Visit 2"
    assert m["condition"] == "With glasses"
    assert m["motif"] == "B"
