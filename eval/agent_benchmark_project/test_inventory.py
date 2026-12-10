from inventory import (
    apply_discount,
    average_price,
    low_stock_skus,
    merge_inventories,
    restock,
    total_value,
)


def test_total_value_single_item():
    assert total_value([{"price": 10.0, "qty": 2}]) == 20.0


def test_total_value_multiple_items():
    items = [{"price": 5.0, "qty": 3}, {"price": 2.5, "qty": 4}]
    assert total_value(items) == 25.0


def test_total_value_empty():
    assert total_value([]) == 0.0


def test_apply_discount_ten_percent():
    assert apply_discount(100.0, 10) == 90.0


def test_apply_discount_twenty_five_percent():
    assert apply_discount(200.0, 25) == 150.0


def test_apply_discount_zero_percent():
    assert apply_discount(50.0, 0) == 50.0


def test_restock_new_sku():
    assert restock({}, "sku-1", 5) == {"sku-1": 5}


def test_restock_existing_sku():
    assert restock({"sku-1": 3}, "sku-1", 5) == {"sku-1": 8}


def test_restock_does_not_mutate_input():
    original = {"sku-1": 3}
    restock(original, "sku-1", 5)
    assert original == {"sku-1": 3}


def test_low_stock_skus_below_threshold():
    inventory = {"a": 1, "b": 10, "c": 3}
    assert low_stock_skus(inventory, 3) == ["a", "c"]


def test_low_stock_skus_none_below_threshold():
    assert low_stock_skus({"a": 10}, 3) == []


def test_merge_inventories_sums_shared_skus():
    a = {"sku-1": 5, "sku-2": 2}
    b = {"sku-1": 3, "sku-3": 7}
    assert merge_inventories(a, b) == {"sku-1": 8, "sku-2": 2, "sku-3": 7}


def test_merge_inventories_empty_b():
    assert merge_inventories({"sku-1": 5}, {}) == {"sku-1": 5}


def test_average_price_single_item():
    assert average_price([{"price": 10.0}]) == 10.0


def test_average_price_multiple_items():
    items = [{"price": 10.0}, {"price": 20.0}, {"price": 30.0}]
    assert average_price(items) == 20.0


def test_average_price_empty():
    assert average_price([]) == 0.0


def test_average_price_two_items():
    items = [{"price": 10.0}, {"price": 30.0}]
    assert average_price(items) == 20.0
