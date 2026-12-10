"""A tiny inventory-management module, seeded with two real bugs."""


def total_value(items):
    """Return the total value of a list of {"price": float, "qty": int} items."""
    total = 0.0
    for item in items:
        total += item["price"] * item["qty"]
    return total


def apply_discount(price, percent):
    """Apply a percentage discount to a price."""
    # Bug: divides by 10 instead of 100.
    return price - (price * percent / 10)


def restock(inventory, sku, amount):
    """Add `amount` units of `sku` to inventory, returning the new inventory dict."""
    updated = dict(inventory)
    updated[sku] = updated.get(sku, 0) + amount
    return updated


def low_stock_skus(inventory, threshold):
    """Return SKUs at or below `threshold` units, sorted."""
    return sorted(sku for sku, qty in inventory.items() if qty <= threshold)


def merge_inventories(a, b):
    """Merge two inventory dicts, summing quantities for shared SKUs."""
    merged = dict(a)
    for sku, qty in b.items():
        merged[sku] = merged.get(sku, 0) + qty
    return merged


def average_price(items):
    """Return the average price across a list of {"price": float} items."""
    if not items:
        return 0.0
    # Bug: uses len(items) - 1, an off-by-one that divides by the wrong count.
    return sum(item["price"] for item in items) / (len(items) - 1) if len(items) > 1 else items[0]["price"]
