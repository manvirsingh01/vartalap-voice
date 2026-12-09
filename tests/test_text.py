from vartalap.engine import split_text
from vartalap.text.normalize import english_number, hindi_number, normalize_text


def test_hindi_numbers():
    assert hindi_number(0) == "शून्य"
    assert hindi_number(45) == "पैंतालीस"
    assert hindi_number(99) == "निन्यानबे"
    assert hindi_number(105) == "एक सौ पाँच"
    assert hindi_number(2500) == "दो हज़ार पाँच सौ"
    assert hindi_number(150000) == "एक लाख पचास हज़ार"
    assert hindi_number(32000000) == "तीन करोड़ बीस लाख"


def test_english_numbers():
    assert english_number(42) == "forty-two"
    assert english_number(1999) == "one thousand nine hundred ninety-nine"


def test_normalize_hindi_sentence():
    out = normalize_text("मेरे पास ₹२,५०० हैं।")
    assert out == "मेरे पास दो हज़ार पाँच सौ रुपये हैं।"


def test_normalize_english_and_codemix():
    assert normalize_text("Dr. Rao paid $20 & got 15% off in 1998.") == \
        "Doctor Rao paid twenty dollars and got fifteen percent off in nineteen ninety-eight."
    out = normalize_text("Meeting at 5 baje. कल 3 बजे मिलते हैं।")
    assert "five" in out and "तीन बजे" in out


def test_normalize_decimal_and_long_digits():
    assert normalize_text("pi is 3.14") == "pi is three point one four"
    assert normalize_text("call 9876543210123") == "call nine eight seven six five four three two one zero one two three"


def test_split_text():
    text = "Short one. " * 50
    chunks = split_text(text, max_chars=100)
    assert all(len(c) <= 100 for c in chunks) and " ".join(chunks) == text.strip()
