import asyncio
from typing import TypedDict
import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from decflow.langgraph import DecflowMiddleware, decide

class Case(TypedDict, total=False):
    message: str
    kind: str
    desk: str

def test_as_a_node_and_as_an_edge(fake):
    fake(["twice", "refund"], ["twice", "billing"])
    graph = StateGraph(Case)
    graph.add_node("read", decide("What is it?", {"refund": "money back", "other": "the rest"}, "message", key="kind"))
    for desk in ("billing", "travel"):
        graph.add_node(desk, lambda s, desk=desk: {"desk": desk})
        graph.add_edge(desk, END)
    graph.add_edge(START, "read")
    graph.add_conditional_edges("read", decide("Which desk?", {"billing": "charges", "travel": "trips"}, lambda s: s["message"]), ["billing", "travel"])
    assert graph.compile().invoke({"message": "You billed me twice"}) == {"message": "You billed me twice", "kind": "refund", "desk": "billing"}

class Model(GenericFakeChatModel):
    def bind_tools(self, tools, **_):
        return self

def guarded(yes, change=lambda: None, wait=False):
    ran = []
    def send(to: str) -> str:
        """Sends the draft."""
        ran.append(to)
        return "sent"
    model = Model(messages=iter([AIMessage("", tool_calls=[{"name": "send", "args": {"to": t}, "id": t} for t in ("ann", "bob")]), AIMessage("finished")]))
    agent = create_agent(model, [send], middleware=[DecflowMiddleware()], checkpointer=InMemorySaver())
    thread = {"configurable": {"thread_id": "1"}}
    go = (lambda x: asyncio.run(agent.ainvoke(x, thread))) if wait else (lambda x: agent.invoke(x, thread))
    out = go({"messages": [("user", "Send it to ann")]})
    held = [i.value["args"]["to"] for i in out.get("__interrupt__", [])]
    change()
    if held:
        before = list(ran)
        out = go(Command(resume={i.id: yes for i in out["__interrupt__"]}))
        assert "bob" not in before
    return held, sorted(ran), out["messages"][-1].text

@pytest.mark.parametrize("wait", [True, False])
@pytest.mark.parametrize("yes", [True, False])
def test_asks_before_a_call_that_goes_too_far(fake, yes, wait):
    fake(['"bob"', "ask"])
    # decflow would now let everything through. The user's no still counts.
    assert guarded(yes, change=fake, wait=wait) == (["bob"], ["ann", "bob"] if yes else ["ann"], "finished")

def test_no_answer_is_no_permission(fake):
    fake(broken=True)
    held, ran, _ = guarded(False)
    assert sorted(held) == ["ann", "bob"] and ran == []
