class ShoppingCart:
    def __init__(self, items=[]):
        self.items = items

    def add(self, name, price, qty=1):
        self.items.append({"name": name, "price": price, "qty": qty})

    def subtotal(self):
        return sum(item["price"] * item["qty"] for item in self.items)

    def total(self, discount_percent=0):
        return round(self.subtotal() - discount_percent, 2)
