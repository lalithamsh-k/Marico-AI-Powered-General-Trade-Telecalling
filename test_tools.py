
# test_tools.py

from tools import (
    get_retailer_context,
    search_products,
    check_inventory,
    get_recommendations,
    validate_order_item,
    manage_pending_order,
    confirm_order,
    get_call_candidates,
)

# -----------------------------------------
# Test retailer context
# -----------------------------------------

retailer_id = "R001"

context = get_retailer_context(retailer_id)

print("RETAILER CONTEXT")
print(context)


# -----------------------------------------
# Test product search
# -----------------------------------------

print("\nPRODUCT SEARCH")

results = search_products("Parachute")

print(results)


# -----------------------------------------
# Test inventory
# -----------------------------------------

print("\nINVENTORY")

print(check_inventory(
    retailer_id,
    "P001",
))


# -----------------------------------------
# Test recommendations
# -----------------------------------------

print("\nRECOMMENDATIONS")

print(get_recommendations(retailer_id))


# -----------------------------------------
# Test order validation
# -----------------------------------------

print("\nVALIDATION")

print(validate_order_item(
    retailer_id=retailer_id,
    sku_id="P001",
    quantity=2,
    unit="piece",
))


# -----------------------------------------
# Test calling scheduler
# -----------------------------------------
from datetime import datetime, time
print("\nCALL CANDIDATES")

print(get_call_candidates(datetime.now().replace(hour=15, minute=0)))
