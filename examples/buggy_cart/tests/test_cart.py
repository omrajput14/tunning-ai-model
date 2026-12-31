import pytest

from cart import ShoppingCart


def test_separate_carts_do_not_share_items():
    cart_a = ShoppingCart()
    cart_a.add("book", 20.0)

    cart_b = ShoppingCart()
    assert cart_b.items == []
    assert cart_b.subtotal() == 0


def test_percentage_discount():
    cart = ShoppingCart()
    cart.add("keyboard", 100.0, qty=2)
    assert cart.subtotal() == 200.0
    assert cart.total(discount_percent=15) == 170.0
    assert cart.total(discount_percent=0) == 200.0
    assert cart.total(discount_percent=100) == 0.0


def test_invalid_discount_raises():
    cart = ShoppingCart()
    cart.add("mouse", 50.0)
    with pytest.raises(ValueError):
        cart.total(discount_percent=-5)
    with pytest.raises(ValueError):
        cart.total(discount_percent=105)
