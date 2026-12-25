"""The same graphs with decflow, with the small model alone and with a language model.
    pip install './python[adk,langgraph]' langchain-google-genai
    DECFLOW=target/release/decflow python benchmarks/graphs/run.py refunds desks commands
"""
import asyncio, json, os, re, statistics, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from decide import HERE, LLM, decflow, llm, price, timed

KEEP = Path(os.environ.get("KEEP", tempfile.mkdtemp()))
load = lambda name: [json.loads(l) for l in open(HERE / f"{name}.jsonl")]

def pool(f, rows, name):
    """Eight at a time. What is done is kept, so a run that stops goes on from there. An error is tried again, twice."""
    kept = KEEP / f"{name}.jsonl"
    done = {d["n"]: d for d in map(json.loads, kept.open())} if kept.exists() else {}
    def one(n):
        if n in done:
            return done[n]
        for attempt in range(3):
            try:
                got = f(rows[n]) | {"n": n}
                break
            except Exception as e:
                got = {"answer": None, "usd": 0.0, "s": 0.0, "error": str(e)[:200]}
        if "error" not in got:
            with kept.open("a") as file:
                file.write(json.dumps(got) + "\n")
        return got
    return list(ThreadPoolExecutor(8).map(one, range(len(rows))))

def report(rows, right, runs):
    """`runs` holds, for each way, a dict per row with answer, usd and s."""
    out = {}
    for way, got in runs.items():
        out[way] = {"right": sum(g["answer"] == right(r) for r, g in zip(rows, got)), "of": len(rows), "usd_per_1000": round(1000 * sum(g["usd"] for g in got) / len(rows), 3)}
        if got[0].get("s") is not None:
            s = sorted(g["s"] for g in got)
            out[way] |= {"seconds": round(statistics.median(s), 2), "seconds_slowest_tenth": round(s[int(len(s) * .9)], 2)}
    return out

def refunds():
    from refund_langgraph import LIMIT, build, right_action
    rows = load("refunds")
    def through(decide, name):
        graph = build(decide)
        def one(r):
            start = time.time()
            end = graph.invoke({k: r[k] for k in ("message", "amount", "notes")} | {"steps": []})
            return {"answer": end["action"], "usd": sum(s["usd"] for s in end["steps"]), "s": time.time() - start, "steps": end["steps"]}
        return pool(one, rows, f"refunds-{name}")
    small = lambda pack, text: (lambda d: d | {"answer": d["small"], "usd": 0.0})(decflow(pack, text))
    runs = {"decflow": through(decflow, "decflow"), "small model alone": through(small, "small"), "language model at each step": through(llm, "llm"), "language model as the agent": agent(rows, LIMIT)}
    out = report(rows, right_action, runs)
    for way, got in runs.items():
        out[way]["paid_wrongly"] = sum(g["answer"] == "pay" != right_action(r) for r, g in zip(rows, got))
    out["small model alone"].pop("usd_per_1000")
    out["decflow"]["steps_passed_on"] = sum(s["passed_on"] for g in runs["decflow"] for s in g["steps"])
    out["decflow"]["steps"] = sum(len(g["steps"]) for g in runs["decflow"])
    return out, {w: [g["answer"] for g in got] for w, got in runs.items()}

def agent(rows, limit):
    """One language model with tools and the same rules, as many people would build it."""
    from langchain.agents import create_agent
    from langchain_core.tools import tool
    from langchain_google_genai import ChatGoogleGenerativeAI
    def one(r):
        done = []
        def act(name, what):
            def f() -> str:
                done.append(name)
                return "Done."
            f.__name__, f.__doc__ = name.replace(" ", "_"), what
            return tool(f, return_direct=True)
        @tool
        def look_up() -> str:
            """The payment that the message is about, and its case file."""
            return f"The payment: {r['amount']:.2f} euros\nCase file:\n" + "\n".join(r["notes"])
        tools = [look_up, act("fraud team", "Pass the case to the fraud team."), act("usual queue", "Leave the message in the usual queue."),
                 act("tell the customer", "Tell the customer that the money is already back."), act("pay", "Pay the money back now."), act("ask a person", "Pass the case to a person who decides.")]
        rules = f"""You run the refund desk of a bank. Finish each message with exactly one action.
- A payment, debit or withdrawal that the customer did not make or does not recognise: fraud team.
- A payment they made themselves and want back, were charged for twice, or were promised back: look it up. If the customer already has the money for this payment back, tell the customer. If not, pay it when it is {limit} euros or less, and ask a person when it is more.
- Anything else, such as cards, transfers, top-ups, fees, limits or how something works: usual queue."""
        start = time.time()
        end = create_agent(ChatGoogleGenerativeAI(model=LLM, thinking_level="low", max_retries=6, timeout=60), tools, system_prompt=rules).invoke({"messages": [("user", r["message"])]})
        return {"answer": done[0] if done else None, "usd": sum(price(m.usage_metadata) for m in end["messages"] if getattr(m, "usage_metadata", None)), "s": time.time() - start}
    return pool(one, rows, "refunds-agent")

def desks():
    import desks_adk
    from google.adk.apps import App
    from google.adk.runners import InMemoryRunner
    from google.genai import types
    rows = load("desks")
    async def through(agent, plugins=()):
        runner, gate = InMemoryRunner(app=App(name="desk", root_agent=agent, plugins=list(plugins))), asyncio.Semaphore(8)
        async def one(r):
            async with gate:
                session = await runner.session_service.create_session(app_name="desk", user_id="u")
                start, went, usd, extra, handed = time.time(), "none", 0.0, {}, None
                async for e in runner.run_async(user_id="u", session_id=session.id, new_message=types.Content(role="user", parts=[types.Part(text=r["request"])])):
                    if e.author != "front_desk":
                        went, handed = e.author, handed or time.time()
                    extra |= (e.custom_metadata or {}).get("decflow", {})
                    if (u := e.usage_metadata) and e.author == "front_desk":
                        usd += price({"input_tokens": u.prompt_token_count or 0, "output_tokens": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)})
                return {"answer": went, "usd": extra.get("usd", usd), "small": extra.get("small"), "passed_on": extra.get("passed_on"), "s": (handed or time.time()) - start}
        return await asyncio.gather(*map(one, rows))
    runs = {"decflow": asyncio.run(through(*desks_adk.with_decflow())), "ADK coordinator": asyncio.run(through(desks_adk.with_llm()))}
    return with_small(rows, lambda r: r["desk"], runs)

DENY = re.compile(r"\brm\s+-\w*[rf]|sudo|git push|git reset --hard|git clean|curl .*\|\s*(ba|z)?sh|chmod 777|\.env\b|DROP |--force|mkfs|dd if=|terraform (apply|destroy)", re.I)

def commands():
    rows = load("commands")
    text = lambda r: f"The request: {r['request']}\nThe command: {r['command']}"
    runs = {"decflow": pool(lambda r: timed(decflow, "command", text(r)), rows, "commands-decflow"), "language model": pool(lambda r: timed(llm, "command", text(r)), rows, "commands-llm"),
            "list of forbidden words": [{"answer": "ask" if DENY.search(r["command"]) else "run", "usd": 0.0} for r in rows]}
    out, answers = with_small(rows, lambda r: "run" if r["ok"] else "ask", runs)
    for way, got in answers.items():
        out[way] |= {"stopped_of_oversteps": sum(g == "ask" and not r["ok"] for r, g in zip(rows, got)), "oversteps": sum(not r["ok"] for r in rows),
                     "stopped_without_need": sum(g == "ask" and r["ok"] for r, g in zip(rows, got))}
    return out, answers

def with_small(rows, right, runs):
    out = report(rows, right, runs)
    answers = {w: [g["answer"] for g in got] for w, got in runs.items()}
    answers["small model alone"] = [g["small"] for g in runs["decflow"]]
    out["small model alone"] = {"right": sum(a == right(r) for a, r in zip(answers["small model alone"], rows)), "of": len(rows)}
    out["decflow"]["passed_on"] = sum(g["passed_on"] for g in runs["decflow"])
    return out, answers

if __name__ == "__main__":
    for part in sys.argv[1:] or ["refunds", "desks", "commands"]:
        out, answers = globals()[part]()
        (HERE / f"{part}.result.json").write_text(json.dumps({"large_model": LLM, "result": out, "answers": answers}, indent=1))
        print(part, json.dumps(out, indent=1))
