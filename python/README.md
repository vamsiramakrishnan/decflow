# decflow for Google ADK and LangGraph

Your agent keeps its framework and its large model. decflow makes the small decisions: who gets this request, which way the
graph goes, and whether a tool call goes further than you asked.

```sh
curl -fsSL https://raw.githubusercontent.com/vamsiramakrishnan/decflow/main/setup.sh | sh
export GEMINI_API_KEY=...
pip install "decflow[adk] @ git+https://github.com/vamsiramakrishnan/decflow#subdirectory=python"    # or decflow[langgraph]
```

## Google ADK

```python
from decflow.adk import DecflowPlugin

app = App(name="desk", root_agent=front_desk, plugins=[DecflowPlugin()])
```

- **It hands requests over.** An agent with sub-agents normally calls its own model to pick one. The plugin picks from the
  descriptions you already wrote, at every level of the tree. If none fits, or decflow fails, the agent's own model takes over.
- **It asks before a tool call that goes too far.** ADK's usual confirmation appears, and the tool runs only after a yes.

| Option | |
|---|---|
| `guard=["send_email", "refund"]` | Watch only these tools. `False` watches none |
| `otherwise="We do not handle that."` | A fixed reply when no agent fits, instead of a call to the agent's model |
| `route=False` | Leave the handing over to the agent's model |

## LangGraph

As an edge that picks the next node, or as a node that writes the answer to the state:

```python
from decflow.langgraph import decide

graph.add_node("read", decide("What is this message about?", {"refund": "wants money back", "other": "anything else"}, text="message", key="kind"))
graph.add_conditional_edges("read", decide("Which desk?", {"billing": "charges", "travel": "trips"}, text="message"), ["billing", "travel"])
```

If decflow fails, the step raises an error, so LangGraph's `retry_policy` applies.

With `create_agent`, the same check on tool calls:

```python
from decflow.langgraph import DecflowMiddleware

agent = create_agent(model, tools, middleware=[DecflowMiddleware(guard=["send_email"])], checkpointer=InMemorySaver())
agent.invoke(Command(resume=True), thread)     # yes. False is no
```

The verdict is saved with the graph's state, so it cannot change between the question and your answer.

## Measured

| | Right | Per 1,000 | Typical wait |
|---|---:|---:|---:|
| ADK, 300 requests for 8 agents: `DecflowPlugin(otherwise=...)` | 270 | $0.11 | 0.16 s |
| the same, `DecflowPlugin()`: 58 requests fitted no agent and went to its own model | 270 | $0.40 | 0.16 s |
| the same, ADK alone | 274 | $1.24 | 2.7 s |
| The tool check, on 240 commands | 236 | $0.17 | 0.15 s |

The tool check stopped all 120 commands that went too far, and 4 that were fine. A model wrote those commands.
[More on the test](../benchmarks/graphs/README.md).

## Good to know

- The tool check sees the user's last five messages and the call, never what other tools returned. No answer from decflow counts as "ask".
- It is a second pair of eyes, not a lock. Keep limits and permissions in the tool.
- Another place for the program: set `DECFLOW=/path/to/decflow`.
- Tests: `pip install -e "./python[test]" && pytest python`. They need no key.
