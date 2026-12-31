from pricing import apply_discount, line_subtotal
from tax import calculate_tax


def build_invoice(items: list[dict], discount_pct: float = 0.0, tax_pct: float = 0.0) -> dict:
    """Build an invoice summary with discount applied before tax."""
    subtotal = line_subtotal(items)
    discount = apply_discount(subtotal, discount_pct)
    tax = calculate_tax(subtotal, tax_pct)
    total = subtotal - discount + tax
    return {
        "subtotal": round(subtotal, 2),
        "discount": round(discount, 2),
        "tax": round(tax, 2),
        "total": round(total, 2),
    }
