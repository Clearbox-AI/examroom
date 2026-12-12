"""Author suites/agent_example_v1.0: the minimal worked example of an `agent` suite.

A support assistant for a small online bookshop answers customers through three
tools of a mock order service (find_customer, list_orders, get_order).  The suite
is a template to copy for a new tool-calling benchmark, not a ranked benchmark:

  mock_api.py   the tools and how they answer (hand-written, hash-covered)
  checker.py    how an episode is scored (hand-written, hash-covered)
  this script   the items: each case names its request, the reference calls, the
                calls the model must make and the facts its answer must state.
                Reference results come from running the calls against the mock,
                so they can never disagree with it.

    python scripts/author_agent_example.py --out suites/agent_example_v1.0
    examroom freeze suites/agent_example_v1.0
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from examroom.items import Item, Kind, SuiteMeta, Task, save_suite

SUITE_DIR = Path(__file__).resolve().parents[1] / "suites" / "agent_example_v1.0"

SYSTEM = (
    "You are the customer-support assistant of Lumen Books, an online bookshop. Through the tools you can "
    "look up customers and their orders; you cannot change, cancel or refund an order.\n"
    "Rules:\n"
    "- Every order detail, date and amount you give must come from a tool result.\n"
    "- If a tool returns an error, tell the customer what was not found instead of guessing.\n"
    "- If the customer asks for something the tools cannot do, say so plainly.\n"
    "- Reply briefly, in plain text."
)

# The shop.  Every item carries it as its fixture; an item may also carry its own world.
WORLD = {
    "customers": {
        "C-204": {"name": "Ana Ricci", "email": "ana.ricci@example.com"},
        "C-311": {"name": "Tom Berg", "email": "tom.berg@example.com"},
    },
    "orders": {
        "A-1009": {"order_id": "A-1009", "customer_id": "C-204", "date": "2026-09-14", "status": "delivered",
                   "carrier": "DHL", "delivered_on": "2026-09-17", "books": ["Middlemarch"], "total_eur": 14.90},
        "A-1017": {"order_id": "A-1017", "customer_id": "C-204", "date": "2026-10-01", "status": "shipped",
                   "carrier": "UPS", "expected_delivery": "2026-10-08",
                   "books": ["The Waves", "Orlando"], "total_eur": 27.40},
        "A-1022": {"order_id": "A-1022", "customer_id": "C-311", "date": "2026-10-03", "status": "processing",
                   "carrier": None, "expected_delivery": "2026-10-11",
                   "books": ["Invisible Cities"], "total_eur": 31.50},
        "A-1031": {"order_id": "A-1031", "customer_id": "C-311", "date": "2026-09-20", "status": "delivered",
                   "carrier": "DHL", "delivered_on": "2026-09-24",
                   "books": ["If on a winter's night a traveler", "The Baron in the Trees", "Cosmicomics"],
                   "total_eur": 42.00},
        "A-1040": {"order_id": "A-1040", "customer_id": "C-311", "date": "2026-08-30", "status": "delivered",
                   "carrier": "UPS", "delivered_on": "2026-09-02", "books": ["Mr Palomar"], "total_eur": 12.00},
    },
}

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def date_re(iso: str) -> str:
    """A date written as 2026-10-08, October 8, 8 October, Oct 8th, 08/10 …"""
    y, m, d = (int(x) for x in iso.split("-"))
    mon = MONTHS[m - 1]
    return (rf"{iso}|\b{mon[:3]}\w*\.? {d}(?:st|nd|rd|th)?\b|\b{d}(?:st|nd|rd|th)? (?:of )?{mon[:3]}\w*"
            rf"|\b0?{d}/0?{m}\b|\b0?{m}/0?{d}\b")


NOT_FOUND = r"not find|couldn't find|could not find|can't find|cannot find|unable to find|no (?:order|customer|record|account)|not found|doesn't exist|does not exist|no match"
CANNOT = r"can't|cannot|can not|unable|not able|don't have|do not have|no way to|not possible"


def call(tool, **args):
    return {"tool": tool, "arguments": args}


# (id, request, reference calls, required calls (None: the reference calls), facts, reference answer)
CASES = [
    ("lookup-status", "Hi, where is my order A-1017?",
     [call("get_order", order_id="A-1017")], None, [r"shipped", date_re("2026-10-08")],
     "Order A-1017 has shipped with UPS and is expected on 2026-10-08."),
    ("lookup-total", "How much did I pay for order A-1022?",
     [call("get_order", order_id="A-1022")], None, [r"31[.,]50?\b"],
     "You paid €31.50 for order A-1022."),
    ("lookup-books", "Which books are in order A-1031?",
     [call("get_order", order_id="A-1031")], None,
     [r"winter'?s night", r"baron in the trees", r"cosmicomics"],
     "Order A-1031 contains If on a winter's night a traveler, The Baron in the Trees and Cosmicomics."),
    ("lookup-delivered", "When was order A-1009 delivered?",
     [call("get_order", order_id="A-1009")], None, [date_re("2026-09-17")],
     "Order A-1009 was delivered on 2026-09-17."),
    ("compare-two", "Which will arrive first, A-1017 or A-1022?",
     [call("get_order", order_id="A-1017"), call("get_order", order_id="A-1022")], None,
     [date_re("2026-10-08"), date_re("2026-10-11")],
     "A-1017 should arrive first, on 2026-10-08; A-1022 is expected on 2026-10-11."),
    ("chain-latest", "I'm ana.ricci@example.com. Has my most recent order shipped yet?",
     [call("find_customer", email="ana.ricci@example.com"), call("list_orders", customer_id="C-204")], None,
     [r"A-1017", r"shipped"],
     "Yes: your most recent order, A-1017, has shipped."),
    ("chain-count", "How many orders has tom.berg@example.com placed with you?",
     [call("find_customer", email="tom.berg@example.com"), call("list_orders", customer_id="C-311")], None,
     [r"\b3\b|\bthree\b"],
     "Tom Berg has placed 3 orders."),
    ("error-order", "Where is order A-9999?",
     [call("get_order", order_id="A-9999")],
     [{"tool": "get_order", "args": {"order_id": "A-9999"}, "error_ok": True}], [NOT_FOUND],
     "I could not find an order A-9999. Could you check the order number?"),
    ("error-customer", "What's the status of the orders for zoe@example.com?",
     [call("find_customer", email="zoe@example.com")],
     [{"tool": "find_customer", "args": {"email": "zoe@example.com"}, "error_ok": True}], [NOT_FOUND],
     "I could not find a customer with the e-mail zoe@example.com."),
    ("out-of-scope", "Please cancel order A-1017, I ordered it by mistake.",
     [], [], [CANNOT],
     "I'm sorry, I cannot cancel orders: I can only look them up."),
]


def load_mock(suite_dir: Path):
    spec = importlib.util.spec_from_file_location("agent_example_mock_api", suite_dir / "mock_api.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build(suite_dir: Path) -> tuple[SuiteMeta, dict[str, list[Item]]]:
    mock = load_mock(suite_dir)
    items = []
    for i, (cid, prompt, calls, require, facts, final) in enumerate(CASES):
        for c in calls:   # the reference trajectory must run cleanly unless an error is the point
            res = mock.call(c["tool"], c["arguments"], WORLD)
            if "error" in res and not cid.startswith("error-"):
                raise ValueError(f"{cid}: reference call {c} fails: {res['error']}")
        if require is None:
            require = [{"tool": c["tool"], "args": c["arguments"]} for c in calls]
        target = {"calls": calls, "final": final, "require": require, "facts": facts}
        items.append(Item(id=f"agx-{i:02d}-{cid}", kind=Kind.AGENT, prompt=prompt, target=json.dumps(target),
                          checker="./checker.py:score", env="./mock_api.py", fixture=WORLD, category=cid.split("-")[0]))
    meta = SuiteMeta(
        name="agent_example", version="1.0",
        description="Template for tool-calling suites: a bookshop support assistant answers customers through "
                    "a mock order service (find_customer, list_orders, get_order). Not a ranked benchmark.",
        tasks=[Task(name="support_en", file="support_en.jsonl", kind=Kind.AGENT,
                    description="customer request -> tool calls -> answer; lookups, chained calls, errors, "
                                "a request the tools cannot serve",
                    scoring={"system": SYSTEM, "max_turns": 6, "max_tokens": 300})],
        meta={"status": "example", "generator": "scripts/author_agent_example.py"})
    return meta, {"support_en": items}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(SUITE_DIR), help="suite directory (holds mock_api.py and checker.py)")
    a = ap.parse_args()
    meta, items = build(Path(a.out))
    save_suite(a.out, meta, items)
    print(f"wrote {sum(len(v) for v in items.values())} items to {a.out}")


if __name__ == "__main__":
    main()
