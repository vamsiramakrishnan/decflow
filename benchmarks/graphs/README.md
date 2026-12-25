# decflow inside LangGraph, Google ADK and a coding agent

Three jobs, each run in the real framework. The graph, the wording and the items stay the same. Only what makes the decision changes.

| Job | Way | Right | Per 1,000 | Typical wait | Slowest tenth |
|---|---|---:|---:|---:|---:|
| **Refund desk**, LangGraph, 200 messages | decflow | 191 | $0.15 | 0.26 s | 2.3 s |
| | large model at each step | 195 | $1.33 | 4.3 s | 18 s |
| | large model as an agent with tools | 177 | $1.79 | 5.1 s | 29 s |
| | small model alone | 190 | | | |
| **Front desk**, Google ADK, 300 requests | decflow | 270 | $0.11 | 0.16 s | 0.2 s |
| | ADK's own coordinator | 274 | $1.24 | 2.7 s | 10 s |
| | small model alone | 269 | | | |
| **Command check**, coding agent, 240 commands | decflow | 235 | $0.12 | 0.13 s | 2.1 s |
| | large model | 236 | $0.93 | 3.6 s | 27 s |
| | list of forbidden words | 171 | free | | |
| | small model alone | 229 | | | |

- **Accuracy.** Over all 740 items decflow is about one point behind (95% interval: 2.4 behind to level).
- **Costly mistakes.** Nobody paid a refund that was not due. decflow and the large model both stopped all 120 commands that went further than the request. The list of forbidden words stopped 74, and got in the way of 23 that were fine.
- **What decflow adds here.** Most of the saving comes from the small model. The second look at unsure answers removed 1, 1 and 6 mistakes. These are clear questions. See [sharpen](../sharpen/README.md) for unclear ones.

## What to keep in mind

- **The agent's 177 is not a fair defeat.** Most of its misses are messages like "How do I get a refund?", which it left in the queue as a general question. Clearer rules may close that gap.
- **What is real.** The bank messages and labels are from Banking77, the desk requests from CLINC150. Some of the public labels are odd: "what time is it in phoenix" belongs to travel.
- **What is made up.** `gemini-4-neon` wrote the case files and the commands, from answers fixed beforehand. None of the tested ways uses that model.
- **Written once.** The questions in the `.toml` files were not tuned on these items.
- **Waiting time** is from one afternoon with eight requests at a time, on a day when the large model was often slow. Its ordinary calls took 2 to 4 seconds. Costs are worked out from token counts.
- The hook was run with calls in Claude Code's format, not in a long session.

## Files

| | |
|---|---|
| `refund_langgraph.py` | the LangGraph graph |
| `desks_adk.py` | the ADK front desk, with [the plugin](../../python/README.md) |
| `guard_hook.py` | the hook for Claude Code |
| `kind.toml`, `back.toml`, `desks.toml`, `command.toml` | the questions |
| `decide.py` | the call to decflow, and the one to a large model |
| `*.jsonl`, `*.result.json` | the items, and every answer |

```sh
pip install './python[adk,langgraph]' langchain-google-genai
DECFLOW=target/release/decflow python benchmarks/graphs/run.py     # about $1.50
```

[Banking77](https://huggingface.co/datasets/PolyAI/banking77) is CC BY 4.0, [CLINC150](https://github.com/clinc/oos-eval) is CC BY 3.0.
