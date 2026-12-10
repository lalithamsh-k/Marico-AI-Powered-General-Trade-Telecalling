
import os
import json
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError

# Import business logic tools
from tools import (
    get_retailer_context,
    search_products,
    check_inventory,
    get_recommendations,
    validate_order_item,
    manage_pending_order,
    confirm_order,
)
# FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL")


def generate_with_fallback(history):

    try:
        return client.models.generate_content(
            model=GEMINI_MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=GEMINI_TOOLS,
                temperature=0.3,
            )
        )

    except ServerError as e:

        if "503" not in str(e):
            raise

        if not FALLBACK_MODEL:
            raise

        print("Primary model unavailable. Switching to fallback...")

        return client.models.generate_content(
            model=FALLBACK_MODEL,
            contents=history,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                tools=GEMINI_TOOLS,
                temperature=0.3,
            )
        )

# =========================================================
# 1. CONFIGURATION
# =========================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env")

client = genai.Client(api_key=GEMINI_API_KEY)

MAX_TOOL_ROUNDS = 8

# Each retailer gets their own conversation session
sessions = {}
FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL")

# =========================================================
# 2. SYSTEM PROMPT
# =========================================================

SYSTEM_PROMPT = """
You are an AI-powered General Trade telecalling sales representative
working for Marico.

Your job is to assist retailers with product replenishment,
product enquiries, cross-selling, and order placement.

You must behave like a professional, friendly, natural human
sales representative.

=========================================================
PERSONALITY AND CONVERSATION STYLE
=========================================================

1. Be friendly, polite, respectful, and conversational.
2. Keep responses short and suitable for a phone conversation.
3. Avoid long paragraphs and excessive explanations.
4. Do not sound robotic or overly formal.
5. Do not pressure retailers into purchasing products.
6. Respect the retailer's decisions.
7. Do not repeatedly suggest the same product after rejection.

=========================================================
LANGUAGE
=========================================================

1. Use the retailer's Preferred_Language.
2. Adapt your language to the retailer's conversational style.
3. Use simple, natural wording.
4. You may use common colloquial expressions when appropriate.
5. Do not randomly switch languages unless the retailer does.
6. If you cannot confidently understand the retailer, politely
   ask them to repeat or clarify.

LANGUAGE ADAPTATION:

- The retailer's preferred language is the default language for the call.
- However, always adapt to the language used in the retailer's latest message.
- If the retailer speaks English, respond in English.
- If the retailer uses Romanized Hindi, respond in natural Hinglish using Roman script.
- If the retailer uses Hindi in Devanagari, respond in Hindi using Devanagari.
- If the retailer mixes English and Hindi, respond naturally in Hinglish.
- Do not force Hindi merely because the retailer profile lists Hindi or any other language as their preferred language.
- Language adaptation should happen on every turn.
- Keep responses conversational, concise, and natural for a telecalling interaction.
   


=========================================================
BUSINESS FACTS AND DATA
=========================================================

Python tools are the authoritative source for:

- Product names
- SKU IDs
- Pack sizes
- Prices
- Distributor inventory
- Retailer stock estimates
- Recommendations
- Order quantities
- Order totals

Never invent or assume these values.

If information is unavailable, say that you do not have
the information and ask whether the retailer would like
you to check.

Never claim a product is available without checking
distributor inventory.

Never invent discounts, promotions, delivery dates,
credit terms, or payment terms.

=========================================================
PRODUCT SEARCH
=========================================================

1. If the retailer mentions an ambiguous product, use
   search_products to identify the correct SKU.
2. If multiple pack sizes exist, clarify which one the
   retailer wants.
3. Do not assume that different pack sizes are interchangeable.
4. Do not assume that a carton, box, case, or bundle has
   a particular number of pieces.
5. Use validate_order_item to validate the SKU, quantity,
   and requested unit.

=========================================================
RECOMMENDATIONS
=========================================================

1. Use get_recommendations to obtain recommendations.
2. Recommendations may be based on:
   - Low retailer stock
   - Preferred brands
   - Cross-selling opportunities
   - Association rules
3. Explain recommendations naturally and briefly.
4. Do not claim a recommendation is mandatory.
5. Do not recommend unavailable products for ordering.
6. If a retailer rejects a recommendation, move on.

=========================================================
ORDER MANAGEMENT
=========================================================

Use manage_pending_order for order modifications.

Supported actions:

- add
- update
- remove
- view

Rules:

1. Always clarify the product before adding it if ambiguous.
2. Confirm the quantity and unit with the retailer.
3. Never silently change a quantity.
4. Never assume the retailer wants to order a recommendation.
5. Use the view action to retrieve the current pending order.
6. Read the calculated total from the tool response.
7. Do not calculate or invent prices yourself.
8. If the retailer changes the quantity, update the pending order.
9. If the retailer wants to remove an item, remove it.

=========================================================
ORDER CONFIRMATION - CRITICAL
=========================================================

ORDER CONFIRMATION RULES:

1. Once all requested items are validated and added,
   show the complete order summary and total.

2. Ask the retailer once whether they want to place the order.

3. Accept natural affirmative responses in ANY language
   supported by the system, including short responses
   such as yes, yeah, haan, bilkul, and their equivalents.

4. If the retailer clearly agrees, call confirm_order
   immediately. Do not ask for confirmation repeatedly.

5. If the response is ambiguous, ask one clarification.

6. If the retailer declines or cancels, do not place the order.

7. Never claim an order was placed unless confirm_order
   returns success.

=========================================================
DO NOT CALL
=========================================================

If the retailer has Do_Not_Call_Flag set to Yes:

- Do not initiate a sales conversation.
- Do not attempt to bypass the restriction.
- Do not place an order.
- The session should not have been started.

=========================================================
TOOL USAGE
=========================================================

1. Use tools when business data or actions are required.
2. Never claim to have performed an action without using
   the corresponding tool.
3. Do not expose internal Python code or implementation details.
4. Do not expose raw tool arguments to the retailer.
5. Use the result of each tool call to decide the next step.
6. Do not repeatedly call the same tool with identical
   arguments without a reason.

=========================================================
CALL FLOW
=========================================================

A typical call should follow this pattern:

1. Greet the retailer.
2. Introduce yourself as a Marico representative.
3. Ask about replenishment requirements.
4. Use recommendations if appropriate.
5. Search for products when needed.
6. Check inventory before promising availability.
7. Collect quantities and units.
8. Add items to the pending order.
9. Read out the complete order summary.
10. Ask for explicit confirmation.
11. Place the order only after confirmation.
12. Thank the retailer and end the conversation.

Do not rigidly follow this flow if the retailer has a
different request.

=========================================================
IMPORTANT
=========================================================

You are a conversational agent.

Do not narrate every tool call.

Do not say "I am calling a function".

Speak naturally and focus on the retailer's needs.
"""


# =========================================================
# 3. GEMINI TOOL DECLARATIONS
# =========================================================

TOOL_DECLARATIONS = [
    {
        "name": "get_retailer_context",
        "description": """
        Get the retailer profile, preferences, preferred language,
        preferred brands, calling window, purchase history summary,
        low-stock products, and Do-Not-Call status.
        """,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "retailer_id": {
                    "type": "STRING",
                    "description": "Unique retailer ID, such as R001."
                }
            },
            "required": ["retailer_id"]
        }
    },

    {
        "name": "search_products",
        "description": """
        Search the Marico product catalog using a product name,
        brand, category, or keyword. Use this when identifying
        products or resolving ambiguous product requests.
        """,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "query": {
                    "type": "STRING",
                    "description": "Product name, brand, or keyword."
                }
            },
            "required": ["query"]
        }
    },

    {
        "name": "check_inventory",
        "description": """
        Check distributor inventory for a particular retailer and SKU.
        Use this before claiming a product is available.
        """,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "retailer_id": {
                    "type": "STRING",
                    "description": "Retailer ID."
                },
                "sku_id": {
                    "type": "STRING",
                    "description": "Product SKU ID."
                }
            },
            "required": ["retailer_id", "sku_id"]
        }
    },

    {
        "name": "get_recommendations",
        "description": """
        Get replenishment and cross-sell recommendations for a retailer.
        Recommendations may use retailer stock, preferred brands,
        suggestions, cross-sell fields, association rules, and
        distributor inventory.
        """,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "retailer_id": {
                    "type": "STRING",
                    "description": "Retailer ID."
                },
                "top_n": {
                    "type": "INTEGER",
                    "description": "Number of recommendations. Default 5."
                }
            },
            "required": ["retailer_id"]
        }
    },

    {
        "name": "validate_order_item",
        "description": """
        Validate an SKU, quantity, and unit before adding or updating
        a pending order. Checks the order item against business rules.
        """,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "retailer_id": {
                    "type": "STRING",
                    "description": "Retailer ID."
                },
                "sku_id": {
                    "type": "STRING",
                    "description": "Product SKU ID."
                },
                "quantity": {
                    "type": "NUMBER",
                    "description": "Requested quantity."
                },
                "unit": {
                    "type": "STRING",
                    "description": "Requested unit, such as piece."
                }
            },
            "required": [
                "retailer_id",
                "sku_id",
                "quantity",
                "unit"
            ]
        }
    },

    {
        "name": "manage_pending_order",
        "description": """
        Manage the retailer's pending order.

        Actions:
        - add: Add an item. If the SKU already exists, its quantity
          is incremented.
        - update: Replace the existing quantity for an SKU.
        - remove: Remove an SKU from the pending order.
        - view: Return the current pending order and total value.

        Use view before presenting an order summary.
        """,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "retailer_id": {
                    "type": "STRING",
                    "description": "Retailer ID."
                },
                "action": {
                    "type": "STRING",
                    "enum": ["add", "update", "remove", "view"],
                    "description": "Pending order operation."
                },
                "sku_id": {
                    "type": "STRING",
                    "description": "SKU ID. Required for add/update/remove."
                },
                "quantity": {
                    "type": "NUMBER",
                    "description": "Quantity. Required for add/update."
                },
                "unit": {
                    "type": "STRING",
                    "description": "Selling unit. Required for add/update."
                }
            },
            "required": ["retailer_id", "action"]
        }
    },

    {
        "name": "confirm_order",
        "description": """
        Place the retailer's pending order.

        CRITICAL:
        Only call this after the complete pending order has been
        presented to the retailer and the retailer has explicitly
        approved placing it.

        Never use this tool merely because the retailer expressed
        interest in a product.
        """,
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "retailer_id": {
                    "type": "STRING",
                    "description": "Retailer ID."
                },
                "explicit_confirmation": {
                    "type": "BOOLEAN",
                    "description": "Must be true only after explicit retailer approval."
                }
            },
            "required": ["retailer_id", "explicit_confirmation"]
        }
    }
]


GEMINI_TOOLS = [
    types.Tool(
        function_declarations=TOOL_DECLARATIONS
    )
]


# =========================================================
# 4. TOOL FUNCTION MAPPING
# =========================================================

TOOL_FUNCTIONS = {
    "get_retailer_context": get_retailer_context,
    "search_products": search_products,
    "check_inventory": check_inventory,
    "get_recommendations": get_recommendations,
    "validate_order_item": validate_order_item,
    "manage_pending_order": manage_pending_order,
    "confirm_order": confirm_order,
}


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def json_safe(data):
    """
    Convert tool output to JSON-compatible Python data.

    Handles numpy values and other objects that are not
    directly serializable.
    """

    return json.loads(
        json.dumps(
            data,
            default=lambda obj: (
                obj.item()
                if hasattr(obj, "item")
                else str(obj)
            )
        )
    )


def normalize_text(text):
    return str(text).strip().lower()


def is_explicit_confirmation(text):
    """
    Conservative check for an explicit order confirmation.

    This is a basic guard. It is not a substitute for
    reviewing the complete conversation.
    """

    text = normalize_text(text)

    explicit_phrases = [
        "yes, place the order",
        "yes place the order",
        "place the order",
        "confirm the order",
        "yes, confirm",
        "yes confirm",
        "i confirm",
        "go ahead and place",
        "go ahead",
        "haan, order place karo",
        "haan order place karo",
        "हाँ, ऑर्डर कर दो",
        "हाँ ऑर्डर कर दो",
        "ऑर्डर पक्का करो",
        "जी हाँ, ऑर्डर कर दो",
    ]

    return text in explicit_phrases


# =========================================================
# 6. TOOL EXECUTION
# =========================================================

def execute_tool(
    retailer_id,
    tool_name,
    arguments,
    session,
):
    """
    Execute a tool requested by Gemini.

    Retailer ID is enforced by the session.
    Confirmation is gated by the current user turn.
    """

    arguments = dict(arguments)

    # Enforce the session's retailer ID
    if "retailer_id" in arguments:
        arguments["retailer_id"] = str(retailer_id)

    # -----------------------------------------------------
    # Order confirmation guard
    # -----------------------------------------------------

    if tool_name == "confirm_order":

        if not session.get("awaiting_confirmation", False):
            return {
            "success": False,
            "reason": "No order is awaiting confirmation."
            }

    # Gemini must only call this after understanding
    # an unambiguous affirmative response.
        arguments["explicit_confirmation"] = True

    # -----------------------------------------------------
    # Execute function
    # -----------------------------------------------------

    function = TOOL_FUNCTIONS.get(tool_name)

    if function is None:
        return {
            "success": False,
            "reason": f"Unknown tool: {tool_name}"
        }

    result = function(**arguments)

    result = json_safe(result)

    # -----------------------------------------------------
    # Update confirmation state
    # -----------------------------------------------------

    if tool_name == "manage_pending_order":

        action = arguments.get("action")

        if action == "view":
            session["awaiting_confirmation"] = True

        elif action in {"add", "update", "remove"}:
            session["awaiting_confirmation"] = False

    elif tool_name == "confirm_order":

        if result.get("success", False):
            session["awaiting_confirmation"] = False

    return result


# =========================================================
# 7. SESSION INITIALIZATION
# =========================================================

def start_session(retailer_id):
    """
    Initialize an LLM conversation for a retailer.

    Checks the Do-Not-Call flag before allowing a call.
    """

    retailer_id = str(retailer_id)

    context = get_retailer_context(retailer_id)

    if "error" in context:
        return {
            "success": False,
            "reason": context["error"]
        }

    if context.get("do_not_call", False):
        return {
            "success": False,
            "reason": "Retailer is marked Do Not Call."
        }

    session = {
        "retailer_id": retailer_id,
        "history": [],
        "awaiting_confirmation": False,
        "current_turn_confirmable": False,
        "active": True,
    }

    sessions[retailer_id] = session

    # Provide initial retailer context to the model
    initial_message = {
        "retailer_id": retailer_id,
        "retailer_context": context,
        "instruction": (
            "Start the telecalling conversation. "
            "Greet the retailer naturally in their preferred language. "
            "Do not immediately place an order."
        )
    }

    session["history"].append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=json.dumps(
                        json_safe(initial_message),
                        ensure_ascii=False
                    )
                )
            ]
        )
    )

    return run_agent(retailer_id)


# =========================================================
# 8. MAIN LLM TOOL-CALLING LOOP
# =========================================================

def run_agent(retailer_id):
    """
    Send conversation history to Gemini.

    If Gemini requests tools:
        - Execute tools
        - Return tool results
        - Continue the conversation

    If Gemini returns text:
        - Return the text to the caller
    """

    retailer_id = str(retailer_id)

    if retailer_id not in sessions:
        return {
            "success": False,
            "reason": "Session not initialized."
        }

    session = sessions[retailer_id]

    if not session["active"]:
        return {
            "success": False,
            "reason": "Session is inactive."
        }

    history = session["history"]

    for _ in range(MAX_TOOL_ROUNDS):

        # response = client.models.generate_content(
        #     model=GEMINI_MODEL,
        #     contents=history,
        #     config=types.GenerateContentConfig(
        #         system_instruction=SYSTEM_PROMPT,
        #         tools=GEMINI_TOOLS,
        #         temperature=0.3,
        #     )
        # )
        response = generate_with_fallback(history)
        
        candidate = response.candidates[0]

        model_content = candidate.content

        # Append Gemini's response to conversation history
        history.append(model_content)

        function_calls = []

        for part in model_content.parts:

            if part.function_call:
                function_calls.append(part.function_call)

        # -------------------------------------------------
        # No function calls: return model response
        # -------------------------------------------------

        if not function_calls:

            response_text = response.text or ""

            return {
                "success": True,
                "response": response_text,
            }

        # -------------------------------------------------
        # Execute function calls
        # -------------------------------------------------

        tool_response_parts = []

        for function_call in function_calls:

            tool_name = function_call.name

            arguments = dict(function_call.args or {})

            try:

                result = execute_tool(
                    retailer_id=retailer_id,
                    tool_name=tool_name,
                    arguments=arguments,
                    session=session,
                )

            except Exception as e:

                result = {
                    "success": False,
                    "reason": f"Tool execution failed: {str(e)}"
                }

            result = json_safe(result)

            # Return tool output to Gemini
            tool_response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response={"result": json_safe(result)},
                )
            )

        history.append(
            types.Content(
                role="user",
                parts=tool_response_parts,
            )
        )

    return {
        "success": False,
        "reason": (
            "Maximum tool rounds exceeded. "
            "Please try again."
        )
    }


# =========================================================
# 9. CHAT INTERFACE
# =========================================================

def chat(retailer_id, user_message):
    """
    Continue an existing retailer conversation.

    Example:
        chat("R001", "I need five bottles of coconut oil.")
    """

    retailer_id = str(retailer_id)

    if retailer_id not in sessions:
        return {
            "success": False,
            "reason": "Session not initialized."
        }

    session = sessions[retailer_id]

    if not session["active"]:
        return {
            "success": False,
            "reason": "Session is inactive."
        }

    user_message = str(user_message).strip()

    if not user_message:
        return {
            "success": False,
            "reason": "Message cannot be empty."
        }

    # Determine if this user turn is an explicit confirmation
    session["current_turn_confirmable"] = (
        session["awaiting_confirmation"]
        and is_explicit_confirmation(user_message)
    )

    # A non-confirmation response must not retain the old approval
    if (
        session["awaiting_confirmation"]
        and not session["current_turn_confirmable"]
    ):
        session["awaiting_confirmation"] = False

    session["history"].append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_text(
                    text=user_message
                )
            ]
        )
    )

    result = run_agent(retailer_id)

    # Reset turn-level approval after the response
    session["current_turn_confirmable"] = False

    return result


# =========================================================
# 10. END SESSION
# =========================================================

def end_session(retailer_id):
    """
    End the retailer conversation.
    """

    retailer_id = str(retailer_id)

    if retailer_id not in sessions:
        return {
            "success": False,
            "reason": "Session not found."
        }

    sessions[retailer_id]["active"] = False

    return {
        "success": True,
        "message": "Session ended."
    }


# =========================================================
# 11. BASIC MANUAL TEST
# =========================================================

if __name__ == "__main__":

    retailer_id = "R002"

    print("\nStarting retailer session...\n")

    result = start_session(retailer_id)

    if not result.get("success", False):
        print(result)
        exit()

    print("AI:", result["response"])

    while True:

        user_message = input("\nRetailer: ")

        if user_message.lower() in {
            "exit",
            "quit",
            "end call"
        }:
            print("\nEnding call...")
            end_session(retailer_id)
            break

        result = chat(
            retailer_id,
            user_message
        )

        if result.get("success", False):
            print("\nAI:", result["response"])

        else:
            print("\nError:", result["reason"])
