def line_subtotal(items: list[dict]) -> float:
    return sum(item["price"] * item["qty"] for item in items)


def apply_discount(amount: float, discount_pct: float) -> float:
    return amount * (discount_pct / 100.0)
