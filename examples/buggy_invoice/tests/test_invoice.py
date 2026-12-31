from invoice import build_invoice


def test_discount_applied_before_tax():
    items = [{"price": 100.0, "qty": 2}]
    inv = build_invoice(items, discount_pct=10.0, tax_pct=18.0)
    assert inv == {
        "subtotal": 200.0,
        "discount": 20.0,
        "tax": 32.4,
        "total": 212.4,
    }


def test_zero_discount_and_zero_tax():
    items = [{"price": 25.5, "qty": 2}]
    inv = build_invoice(items, discount_pct=0.0, tax_pct=0.0)
    assert inv == {"subtotal": 51.0, "discount": 0.0, "tax": 0.0, "total": 51.0}
