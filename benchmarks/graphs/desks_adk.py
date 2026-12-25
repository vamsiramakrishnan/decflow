"""A front desk in Google ADK. An ordinary ADK coordinator lets its model hand the request over. `FrontDesk` asks decflow."""
import tomllib
from google.adk.agents import BaseAgent, LlmAgent
from google.adk.events import Event
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from decide import HERE, LLM, decflow

DESKS = tomllib.loads((HERE / "desks.toml").read_text())["checks"][0]["criteria"]
say = lambda text: types.Content(role="model", parts=[types.Part(text=text)])

def specialists():
    """The real ones would call a model. For the test they only say who they are."""
    answer = lambda name: lambda callback_context, llm_request: LlmResponse(content=say(f"{name} here"))
    return [LlmAgent(name=n, model=LLM, description=d, before_model_callback=answer(n)) for n, d in DESKS.items() if n != "none"]

class FrontDesk(BaseAgent):
    async def _run_async_impl(self, ctx):
        import asyncio
        reply = await asyncio.to_thread(decflow, "desks", ctx.user_content.parts[0].text)
        ctx.session.state["reply"] = reply
        if reply["answer"] == "none":
            yield Event(author=self.name, content=say("None of our desks handles that."), custom_metadata=reply)
            return
        yield Event(author=self.name, custom_metadata=reply)
        async for event in self.find_agent(reply["answer"]).run_async(ctx):
            yield event

def with_decflow():
    return FrontDesk(name="front_desk", sub_agents=specialists())

def with_llm():
    return LlmAgent(name="front_desk", model=LLM, sub_agents=specialists(),
                    instruction="Hand the request over to the desk that handles it. If none of the desks handles it, do not hand it over. Reply only: none.",
                    generate_content_config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="low")))
