"""Two ways to answer the same question: decflow and a large language model. A graph takes either."""
import json, os, subprocess, time, tomllib
from pathlib import Path

HERE = Path(__file__).parent
LLM = "gemini-4-helium"
DECFLOW = os.environ.get("DECFLOW", "decflow")

def decflow(pack, text):
    """Returns the answer, what it cost, and what the small model alone would have said."""
    out = subprocess.run([DECFLOW, "cascade", "--pack", HERE / f"{pack}.toml", "--input", "-"], input=text, capture_output=True, text=True, check=True)
    result = json.loads(out.stdout)["result"]
    answer = next(iter(result["outcomes"].values()))
    return {"answer": answer["final_value"], "usd": result["telemetry"]["est_usd"], "small": answer["fast_value"], "passed_on": answer["escalated"]}

def llm(pack, text):
    from langchain_google_genai import ChatGoogleGenerativeAI
    check = tomllib.loads((HERE / f"{pack}.toml").read_text())["checks"][0]
    options = "\n".join(f"- {k}: {v}" for k, v in check["criteria"].items())
    schema = {"title": "Answer", "type": "object", "properties": {"answer": {"type": "string", "enum": list(check["criteria"])}}, "required": ["answer"]}
    model = ChatGoogleGenerativeAI(model=LLM, thinking_level="low", max_retries=6, timeout=60).with_structured_output(schema, include_raw=True)
    reply = model.invoke(f"{check['instructions']}\n{options}\n\n{text}")
    return {"answer": (reply["parsed"] or {}).get("answer"), "usd": price(reply["raw"].usage_metadata)}

def price(usage):
    """Dollars per million tokens, as in crates/decflow-core/src/telemetry.rs. Thinking counts as output."""
    return (usage["input_tokens"] * 1.0 + usage["output_tokens"] * 5.0) / 1e6

def timed(decide, pack, text):
    start = time.time()
    return {**decide(pack, text), "s": time.time() - start}
