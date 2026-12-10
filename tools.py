
# tools.py

import pandas as pd
import numpy as np
import json
import re
from pathlib import Path
from datetime import datetime, time
from difflib import SequenceMatcher

DATA_DIR = Path("data")

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

retailers = pd.read_csv(DATA_DIR / "retailer_master_profile.csv")
fact = pd.read_csv(DATA_DIR / "retailer_sku_fact_table.csv")
products = pd.read_csv(DATA_DIR / "products.csv")
inventory = pd.read_csv(DATA_DIR / "distributor_inventory.csv")

# Association rules: adapt this path if needed
RULES_PATH = DATA_DIR / "association_rules.json"

if RULES_PATH.exists():
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        association_rules = json.load(f)
else:
    association_rules = []

# Convert numeric fields safely
numeric_columns = [
    "Est_Retailer_Stock",
    "Days_of_Stock_Left",
    "Average_Monthly_Quantity_Units",
    "Last_Order_Quantity_Units",
    "Previous_Order_Quantity_Units",
    "Available_Stock_Units",
    "Distributor_Billing_Price_INR",
]

for df in [fact, products, inventory]:
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def get_row(df, column, value):
    """Get the first matching row."""
    rows = df[df[column].astype(str) == str(value)]

    if rows.empty:
        return None

    return rows.iloc[0]


def safe_float(value, default=0.0):
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


def is_do_not_call(retailer):
    value = str(retailer.get("Do_Not_Call_Flag", "No")).strip().lower()
    return value in {"yes", "true", "1", "y"}


def normalize_text(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())


# ---------------------------------------------------------
# TOOL 1: RETAILER CONTEXT
# ---------------------------------------------------------

def get_retailer_context(retailer_id):
    """
    Retrieve retailer profile, purchase history,
    preferences, and low-stock products.
    """

    retailer = get_row(retailers, "Retailer_ID", retailer_id)

    if retailer is None:
        return {"error": "Retailer not found"}

    retailer_data = retailer.to_dict()

    retailer_skus = fact[
        fact["Retailer_ID"].astype(str) == str(retailer_id)
    ]

    low_stock = retailer_skus[
        retailer_skus["Days_of_Stock_Left"] <= 5
    ]

    low_stock_products = []

    for _, row in low_stock.iterrows():
        low_stock_products.append({
            "SKU_ID": row["SKU_ID"],
            "Product_Name": row.get("Product_Name"),
            "Brand": row.get("Brand"),
            "Pack_Size": row.get("Pack_Size"),
            "Estimated_Stock": safe_float(
                row.get("Est_Retailer_Stock")
            ),
            "Days_of_Stock_Left": safe_float(
                row.get("Days_of_Stock_Left")
            ),
            "Last_Order_Quantity": safe_float(
                row.get("Last_Order_Quantity_Units")
            ),
        })

    return {
        "retailer": retailer_data,
        "low_stock_products": low_stock_products,
        "do_not_call": is_do_not_call(retailer),
    }


# ---------------------------------------------------------
# TOOL 2: SEARCH PRODUCTS
# ---------------------------------------------------------

def search_products(query):
    """
    Search products by name, brand, category, or SKU.
    """

    query = normalize_text(query)

    if not query:
        return {"error": "Search query is empty"}

    searchable_columns = [
        "SKU_ID",
        "Product_Name",
        "Brand",
        "Category",
        "Pack_Size",
    ]

    mask = pd.Series(False, index=products.index)

    for col in searchable_columns:
        if col in products.columns:
            mask |= products[col].astype(str).str.lower().str.contains(
                re.escape(query), na=False
            )

    results = products[mask]

    return results.to_dict(orient="records")


# ---------------------------------------------------------
# TOOL 3: CHECK DISTRIBUTOR INVENTORY
# ---------------------------------------------------------

def check_inventory(retailer_id, sku_id):
    """
    Check the stock at the retailer's mapped distributor.
    """

    retailer = get_row(retailers, "Retailer_ID", retailer_id)

    if retailer is None:
        return {"error": "Retailer not found"}

    distributor_id = retailer["Distributor_ID"]

    stock = inventory[
        (inventory["Distributor_ID"].astype(str)
         == str(distributor_id))
        &
        (inventory["SKU_ID"].astype(str) == str(sku_id))
    ]

    if stock.empty:
        return {
            "available": False,
            "reason": "SKU not found in mapped distributor inventory",
        }

    row = stock.iloc[0]

    available_stock = safe_float(row["Available_Stock_Units"])

    return {
        "retailer_id": retailer_id,
        "distributor_id": distributor_id,
        "sku_id": sku_id,
        "available_stock": available_stock,
        "available": available_stock > 0,
        "stock_status": row.get("Stock_Status"),
    }


# ---------------------------------------------------------
# TOOL 4: GET RECOMMENDATIONS
# ---------------------------------------------------------

def get_recommendations(retailer_id, top_n=5):
    """
    Generate replenishment and cross-sell recommendations.

    Sources:
    1. Low retailer stock
    2. Cross-sell / Suggestions fields
    3. Association rules
    4. Distributor stock availability
    """

    context = get_retailer_context(retailer_id)

    if "error" in context:
        return context

    retailer = context["retailer"]

    candidates = {}

    def add_candidate(sku_id, reason, score):
        sku_id = str(sku_id)

        if sku_id not in candidates:
            candidates[sku_id] = {
                "SKU_ID": sku_id,
                "reasons": [],
                "score": 0.0,
            }

        if reason not in candidates[sku_id]["reasons"]:
            candidates[sku_id]["reasons"].append(reason)
            candidates[sku_id]["score"] += score
    # -----------------------------------------
    # A. Replenishment recommendations
    # -----------------------------------------

    for item in context["low_stock_products"]:
        add_candidate(
            item["SKU_ID"],
            "Low retailer stock",
            10.0 / (1.0 + item["Days_of_Stock_Left"]),
        )

    # -----------------------------------------
    # B. Preferred brand recommendations
    # -----------------------------------------

    preferred_brands = {
        brand.strip().lower()
        for brand in str(retailer.get("Preferred_Brands", "")).split(",")
        if brand.strip()
    }

    for _, product in products.iterrows():

        brand = str(product.get("Brand", "")).strip().lower()

        if brand in preferred_brands:
            add_candidate(
                product["SKU_ID"],
                "Preferred brand",
                5.0,
            )

    # -----------------------------------------
    # C. Existing cross-sell / suggestion fields
    # -----------------------------------------

    for column in ["Cross_Sell_Opportunity", "Suggestions"]:
        value = retailer.get(column)

        if pd.isna(value) or not str(value).strip():
            continue

        # Supports simple comma-separated values
        for suggestion in str(value).split(","):
            suggestion = suggestion.strip()

            if not suggestion:
                continue

            matches = search_products(suggestion)

            for product in matches:
                add_candidate(
                    product["SKU_ID"],
                    f"Retailer {column}",
                    3.0,
                )

    # -----------------------------------------
    # D. Association rules
    # -----------------------------------------

    retailer_skus = set(
        fact[
            fact["Retailer_ID"].astype(str) == str(retailer_id)
        ]["SKU_ID"].astype(str)
    )

    for rule in association_rules:

        antecedents = rule.get("antecedents", [])
        consequents = rule.get("consequents", [])

        if isinstance(antecedents, str):
            antecedents = [antecedents]

        if isinstance(consequents, str):
            consequents = [consequents]

        # Apply a rule only if all antecedents are present
        if not set(map(str, antecedents)).issubset(retailer_skus):
            continue

        lift = safe_float(rule.get("lift"))
        confidence = safe_float(rule.get("confidence"))

        rule_score = max(0, lift - 1) * confidence

        for sku_id in consequents:
            add_candidate(
                sku_id,
                "Association rule",
                rule_score,
            )

    # -----------------------------------------
    # E. Filter by distributor inventory
    # -----------------------------------------

    recommendations = []

    for sku_id, candidate in candidates.items():

        stock_info = check_inventory(retailer_id, sku_id)

        if not stock_info.get("available", False):
            continue

        product = get_row(products, "SKU_ID", sku_id)

        if product is None:
            continue

        recommendations.append({
            "SKU_ID": sku_id,
            "Product_Name": product.get("Product_Name"),
            "Brand": product.get("Brand"),
            "Pack_Size": product.get("Pack_Size"),
            "Billing_Price": product.get(
                "Distributor_Billing_Price_INR"
            ),
            "Available_Stock": stock_info["available_stock"],
            "Reasons": candidate["reasons"],
            "Score": candidate["score"],
        })

    recommendations.sort(
        key=lambda x: x["Score"],
        reverse=True,
    )

    return recommendations[:top_n]


#--------------------------------------------------------------------------------------------------------



# ---------------------------------------------------------
# TOOL 5: VALIDATE ORDER ITEM
# ---------------------------------------------------------

def validate_order_item(retailer_id, sku_id, quantity, unit):
    """
    Validate requested SKU, unit, quantity and distributor stock.

    No automatic box-to-piece conversion is performed unless
    a verified conversion factor is available.
    """

    if quantity <= 0:
        return {
            "valid": False,
            "reason": "Quantity must be greater than zero",
        }

    product = get_row(products, "SKU_ID", sku_id)

    if product is None:
        return {
            "valid": False,
            "reason": "SKU does not exist",
        }

    selling_unit = str(product.get("Selling_Unit", "")).strip()
    requested_unit = str(unit).strip()

    if normalize_text(selling_unit) != normalize_text(requested_unit):
        return {
            "valid": False,
            "reason": f"Expected unit: {selling_unit}",
            "requested_unit": requested_unit,
        }

    stock_info = check_inventory(retailer_id, sku_id)

    if not stock_info.get("available", False):
        return {
            "valid": False,
            "reason": "Product unavailable at mapped distributor",
        }

    available_stock = stock_info["available_stock"]

    if quantity > available_stock:
        return {
            "valid": False,
            "reason": "Requested quantity exceeds available stock",
            "available_stock": available_stock,
        }

    price = safe_float(
        product.get("Distributor_Billing_Price_INR")
    )

    return {
        "valid": True,
        "retailer_id": retailer_id,
        "sku_id": sku_id,
        "product_name": product["Product_Name"],
        "quantity": quantity,
        "unit": selling_unit,
        "billing_price": price,
        "order_value": quantity * price,
        "available_stock": available_stock,
    }


# ---------------------------------------------------------
# TOOL 6: MANAGE PENDING ORDER
# ---------------------------------------------------------

pending_orders = {}


def manage_pending_order(
    retailer_id,
    action,
    sku_id=None,
    quantity=None,
    unit=None,
):
    """
    Actions:
    - add
    - update
    - remove
    - view
    """

    retailer_id = str(retailer_id)

    if retailer_id not in pending_orders:
        pending_orders[retailer_id] = {}

    order = pending_orders[retailer_id]

    # -----------------------------------------
    # View pending order
    # -----------------------------------------

    if action == "view":
        items = list(order.values())

        total_value = sum(
            item["Quantity"] * item["Billing_Price"]
            for item in items
        )

        # Recalculate each item's subtotal too
        for item in items:
            item["Order_Value"] = round(
                item["Quantity"] * item["Billing_Price"],
                2,
            )

        return {
            "items": items,
            "total_value": round(total_value, 2),
        }

    # -----------------------------------------
    # Remove item
    # -----------------------------------------

    if action == "remove":

        if str(sku_id) not in order:
            return {
                "success": False,
                "reason": "SKU is not in pending order",
            }

        del order[str(sku_id)]

        return {
            "success": True,
            "message": "Item removed",
        }

    # -----------------------------------------
    # Add or update item
    # -----------------------------------------

    if action not in {"add", "update"}:
        return {
            "success": False,
            "reason": "Invalid action",
        }

    validation = validate_order_item(
        retailer_id,
        sku_id,
        quantity,
        unit,
    )

    if not validation["valid"]:
        return validation

    sku_id = str(sku_id)

    # When updating, replace the existing quantity.
    # When adding an existing SKU, add to its quantity.
    if action == "add" and sku_id in order:

        quantity += order[sku_id]["Quantity"]

        validation = validate_order_item(
            retailer_id,
            sku_id,
            quantity,
            unit,
        )

        if not validation["valid"]:
            return validation

    order[sku_id] = {
        "SKU_ID": sku_id,
        "Product_Name": validation["product_name"],
        "Quantity": quantity,
        "Unit": validation["unit"],
        "Billing_Price": validation["billing_price"],
        "Order_Value": validation["order_value"],
    }

    return {
        "success": True,
        "pending_order": list(order.values()),
    }


# ---------------------------------------------------------
# TOOL 7: CONFIRM ORDER
# ---------------------------------------------------------

def confirm_order(retailer_id, explicit_confirmation=False):
    """
    Persist a confirmed order and deduct distributor stock.

    The LLM must only call this after explicit retailer consent.
    """

    if explicit_confirmation is not True:
        return {
            "success": False,
            "reason": "Explicit retailer confirmation required",
        }

    retailer_id = str(retailer_id)

    if retailer_id not in pending_orders:
        return {
            "success": False,
            "reason": "No pending order",
        }

    order = pending_orders[retailer_id]

    if not order:
        return {
            "success": False,
            "reason": "Pending order is empty",
        }

    retailer = get_row(retailers, "Retailer_ID", retailer_id)

    if retailer is None:
        return {
            "success": False,
            "reason": "Retailer not found",
        }

    distributor_id = retailer["Distributor_ID"]

    # Revalidate every item before saving
    for sku_id, item in order.items():

        validation = validate_order_item(
            retailer_id,
            sku_id,
            item["Quantity"],
            item["Unit"],
        )

        if not validation["valid"]:
            return {
                "success": False,
                "reason": "Order validation failed",
                "sku_id": sku_id,
                "details": validation,
            }

    order_id = f"ORD-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    order_records = []

    for sku_id, item in order.items():

        order_records.append({
            "Order_ID": order_id,
            "Retailer_ID": retailer_id,
            "Distributor_ID": distributor_id,
            "SKU_ID": sku_id,
            "Product_Name": item["Product_Name"],
            "Quantity": item["Quantity"],
            "Unit": item["Unit"],
            "Billing_Price_INR": item["Billing_Price"],
            "Order_Value_INR": item["Order_Value"],
            "Confirmation_Status": "CONFIRMED",
            "Order_Date": datetime.now().isoformat(),
        })

    order_df = pd.DataFrame(order_records)

    orders_path = DATA_DIR / "orders.csv"

    if orders_path.exists():
        existing_orders = pd.read_csv(orders_path)

        order_df = pd.concat(
            [existing_orders, order_df],
            ignore_index=True,
        )

    order_df.to_csv(orders_path, index=False)

    # Deduct inventory
    for sku_id, item in order.items():

        mask = (
            (inventory["Distributor_ID"].astype(str)
             == str(distributor_id))
            &
            (inventory["SKU_ID"].astype(str)
             == str(sku_id))
        )

        inventory.loc[mask, "Available_Stock_Units"] -= (
            item["Quantity"]
        )

    inventory.to_csv(
        DATA_DIR / "distributor_inventory.csv",
        index=False,
    )

    # Clear pending order
    del pending_orders[retailer_id]

    return {
        "success": True,
        "order_id": order_id,
        "message": "Order confirmed and saved",
        "order_records": order_records,
    }


#====================================================================================================


# ---------------------------------------------------------
# CALLING SCHEDULER
# ---------------------------------------------------------

def parse_time_value(value):
    """
    Parse times such as:
    10 AM
    10:30 AM
    14:00
    """

    value = str(value).strip().upper()

    for fmt in ["%I:%M %p", "%I %p", "%H:%M"]:
        try:
            return datetime.strptime(value, fmt).time()
        except ValueError:
            continue

    return None


def is_within_calling_window(window, current_time):
    """
    Check if current time falls within the retailer's
    preferred calling window.

    Supports formats like:
    '10 AM - 12 PM'
    '10:30 AM - 1:30 PM'
    '14:00 - 16:00'
    """

    if pd.isna(window):
        return False

    window = str(window).strip()

    parts = re.split(r"\s*(?:-|to)\s*", window, flags=re.I)

    if len(parts) != 2:
        return False

    start = parse_time_value(parts[0])
    end = parse_time_value(parts[1])

    if start is None or end is None:
        return False

    now = current_time.time()

    if start <= end:
        return start <= now <= end

    # Window spans midnight
    return now >= start or now <= end


def get_call_candidates(current_time=None):
    """
    Return eligible retailers ranked by calling priority.
    """

    if current_time is None:
        current_time = datetime.now()

    candidates = []

    for _, retailer in retailers.iterrows():

        retailer_id = retailer["Retailer_ID"]

        # -----------------------------------------
        # 1. Do-not-call check
        # -----------------------------------------

        if is_do_not_call(retailer):
            continue

        # -----------------------------------------
        # 2. Preferred calling window
        # -----------------------------------------

        window = retailer.get("Preferred_Calling_Window")

        if not is_within_calling_window(window, current_time):
            continue

        # -----------------------------------------
        # 3. Fetch SKU-level data
        # -----------------------------------------

        retailer_skus = fact[
            fact["Retailer_ID"].astype(str)
            == str(retailer_id)
        ]

        if retailer_skus.empty:
            continue

        # -----------------------------------------
        # 4. Stock urgency
        # -----------------------------------------

        urgent_skus = retailer_skus[
            retailer_skus["Days_of_Stock_Left"] <= 5
        ]

        stock_urgency = (
            1.0 / (
                1.0 + urgent_skus["Days_of_Stock_Left"].mean()
            )
            if not urgent_skus.empty
            else 0.0
        )

        # -----------------------------------------
        # 5. Purchase frequency
        # -----------------------------------------

        purchase_frequency = safe_float(
            retailer.get("Purchase_Frequency_Days")
        )

        days_since_order = safe_float(
            retailer_skus["Days_Since_Last_Order"].max()
        )

        is_due = (
            purchase_frequency > 0
            and days_since_order >= purchase_frequency
        )

        has_urgent_stock = not urgent_skus.empty

        if not is_due and not has_urgent_stock:
            continue

        # -----------------------------------------
        # 6. Priority score
        # -----------------------------------------

        typical_order_value = safe_float(
            retailer.get("Typical_Order_Value_INR")
        )

        # Log transformation prevents very high-value
        # retailers from dominating the score.
        revenue_score = np.log1p(
            max(0, typical_order_value)
        )

        priority_score = (
            0.6 * stock_urgency
            + 0.3 * float(is_due)
            + 0.1 * revenue_score
        )

        candidates.append({
            "Retailer_ID": retailer_id,
            "Retailer_Name": retailer.get("Retailer_Name"),
            "Preferred_Language": retailer.get(
                "Preferred_Language"
            ),
            "Distributor_ID": retailer.get("Distributor_ID"),
            "Low_Stock_SKU_Count": len(urgent_skus),
            "Is_Replenishment_Due": is_due,
            "Typical_Order_Value_INR": typical_order_value,
            "Priority_Score": priority_score,
        })

    candidates.sort(
        key=lambda x: x["Priority_Score"],
        reverse=True,
    )

    return candidates
