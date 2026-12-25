"""A refund desk in LangGraph. The graph stays the same, and `decide` is decflow or a language model."""
from operator import add
from typing import Annotated, TypedDict
from langgraph.graph import END, START, StateGraph
from decide import timed

LIMIT = 100

class Case(TypedDict):
    message: str
    amount: float
    notes: list
    kind: str
    back: str
    action: str
    steps: Annotated[list, add]

def build(decide):
    def judge(pack, text):
        step = timed(decide, pack, text)
        return {pack: step["answer"], "steps": [{"pack": pack, **step}]}

    def act(case):
        if case["kind"] == "unknown":
            return {"action": "fraud team"}
        if case["kind"] == "other":
            return {"action": "usual queue"}
        if case.get("back") == "yes":
            return {"action": "tell the customer"}
        # Money moves only on a clear no. Without an answer, a person decides.
        return {"action": "pay" if case.get("back") == "no" and case["amount"] <= LIMIT else "ask a person"}

    graph = StateGraph(Case)
    graph.add_node("read", lambda c: judge("kind", c["message"]))
    graph.add_node("look_up", lambda c: judge("back", f"The payment: {c['amount']:.2f} euros\nCase file:\n" + "\n".join(c["notes"])))
    graph.add_node("act", act)
    graph.add_edge(START, "read")
    graph.add_conditional_edges("read", lambda c: "look_up" if c["kind"] == "refund" else "act")
    graph.add_edge("look_up", "act")
    graph.add_edge("act", END)
    return graph.compile()

def right_action(row):
    """What the desk should do, from the labels."""
    if row["kind"] != "refund":
        return "fraud team" if row["kind"] == "unknown" else "usual queue"
    return "tell the customer" if row["back"] == "yes" else "pay" if row["amount"] <= LIMIT else "ask a person"
