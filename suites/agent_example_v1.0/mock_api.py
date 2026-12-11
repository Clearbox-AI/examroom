"""agent_example v1.0: mock order service of a small online bookshop.

This is the template for an `agent` suite's mock API (the item's `env`).  examroom
needs two names from it:

  TOOLS   the tool definitions the model sees, MCP-style {"name", "description",
          "inputSchema"} (the same shape an MCP server lists)
  call(name, arguments, fixture) -> dict
          answers one tool call.  `fixture` is the item's own world (here the
          shop's customers and orders), so every item is deterministic and its
          correct answer is known in advance.  Return problems as {"error": ...}
          results the model can read and act on; an exception stops the run.

The module is hash-covered with the suite: editing it after `examroom freeze`
means a new suite version.
"""

from __future__ import annotations

TOOLS = [
    {"name": "find_customer",
     "description": "Find a customer by e-mail address. Returns the customer id and name.",
     "inputSchema": {"type": "object", "properties": {"email": {"type": "string"}},
                     "required": ["email"], "additionalProperties": False}},
    {"name": "list_orders",
     "description": "List a customer's orders, newest first, with date and status.",
     "inputSchema": {"type": "object", "properties": {"customer_id": {"type": "string"}},
                     "required": ["customer_id"], "additionalProperties": False}},
    {"name": "get_order",
     "description": "Full details of one order: status, carrier, expected or actual delivery date, "
                    "books, number of books and total paid.",
     "inputSchema": {"type": "object", "properties": {"order_id": {"type": "string"}},
                     "required": ["order_id"], "additionalProperties": False}},
]

_SCHEMAS = {t["name"]: t["inputSchema"] for t in TOOLS}


def _check(name: str, arguments: dict) -> str | None:
    """Strict argument check against the schema: what a real API would reject."""
    schema = _SCHEMAS[name]
    unknown = set(arguments) - set(schema["properties"])
    if unknown:
        return f"unknown argument(s): {', '.join(sorted(unknown))}"
    missing = [k for k in schema["required"] if k not in arguments]
    if missing:
        return f"missing argument(s): {', '.join(missing)}"
    bad = [k for k, v in arguments.items() if not isinstance(v, str)]
    if bad:
        return f"{', '.join(bad)} must be a string"
    return None


def call(name: str, arguments: dict, fixture: dict) -> dict:
    if name not in _SCHEMAS:
        return {"error": f"unknown tool {name}"}
    problem = _check(name, arguments)
    if problem:
        return {"error": problem}
    customers, orders = fixture["customers"], fixture["orders"]
    if name == "find_customer":
        email = arguments["email"].strip().lower()
        for cid, c in customers.items():
            if c["email"] == email:
                return {"customer_id": cid, "name": c["name"]}
        return {"error": f"no customer with e-mail {arguments['email']}"}
    if name == "list_orders":
        cid = arguments["customer_id"]
        if cid not in customers:
            return {"error": f"no customer {cid}"}
        mine = sorted((o for o in orders.values() if o["customer_id"] == cid), key=lambda o: o["date"], reverse=True)
        return {"customer_id": cid, "count": len(mine),
                "orders": [{"order_id": o["order_id"], "date": o["date"], "status": o["status"]} for o in mine]}
    order = orders.get(arguments["order_id"].strip().upper())
    if order is None:
        return {"error": f"no order {arguments['order_id']}"}
    return {**order, "n_books": len(order["books"])}
