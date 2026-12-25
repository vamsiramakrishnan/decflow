"""graph.add_conditional_edges(START, decide("Which desk?", {"billing": "charges", "travel": "trips"}, text="message"))"""
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated
from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.agents.middleware.types import PrivateStateAttr
from langchain_core.messages import ToolMessage
from langgraph.types import interrupt
from typing_extensions import NotRequired
from . import ask, oversteps, watched

def decide(question, options, text, key=None):
    """An edge that returns the label or, with `key`, a node that writes it to that key.
    `text` is a key of the state, or a function that takes the state and returns the text."""
    def step(state):
        found = ask(question, options, text(state) if callable(text) else state[text])["answer"]
        return {key: found} if key else found
    step.__name__ = key or "decide"
    return step

class _State(AgentState):
    decflow_held: NotRequired[Annotated[list[str], PrivateStateAttr]]

class DecflowMiddleware(AgentMiddleware):
    """Asks the user before a tool call that goes further than the request. Needs a checkpointer.
    guard: True, or the names of the tools to watch. Answer with Command(resume=True) or Command(resume=False)."""
    state_schema = _State

    def __init__(self, guard=True):
        super().__init__()
        self.guard = guard

    def after_model(self, state, runtime):
        # Kept in the state, so that the answer cannot change between the question and the user's reply.
        said = [m.text for m in state["messages"] if m.type == "human"]
        calls = [c for c in getattr(state["messages"][-1], "tool_calls", []) if watched(self.guard, c["name"])]
        with ThreadPoolExecutor(8) as pool:
            held = pool.map(lambda c: oversteps(said, c["name"], c["args"]), calls)
            return {"decflow_held": [c["id"] for c, over in zip(calls, held) if over]}

    async def aafter_model(self, state, runtime):
        import asyncio
        return await asyncio.to_thread(self.after_model, state, runtime)

    def wrap_tool_call(self, request, handler):
        return _no(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return _no(request) or await handler(request)

def _no(request):
    call = request.tool_call
    if call["id"] not in request.state.get("decflow_held", []):
        return None
    if interrupt({"tool": call["name"], "args": call["args"], "question": f"{call['name']} may go further than you asked. Run it?"}) is True:
        return None
    return ToolMessage("The user said no to this tool call.", tool_call_id=call["id"], name=call["name"], status="error")
