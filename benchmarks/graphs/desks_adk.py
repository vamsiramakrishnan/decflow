"""A front desk in Google ADK. An ordinary coordinator lets its model hand the request over. With the plugin, decflow does it."""
import tomllib
from google.adk.agents import LlmAgent
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from decflow.adk import DecflowPlugin
from decide import HERE, LLM

DESKS = tomllib.loads((HERE / "desks.toml").read_text())["checks"][0]["criteria"]
say = lambda text: types.Content(role="model", parts=[types.Part(text=text)])

def specialists():
    """The real ones would call a model. For the test they only say who they are."""
    answer = lambda name: lambda callback_context, llm_request: LlmResponse(content=say(f"{name} here"))
    return [LlmAgent(name=n, model=LLM, description=d, before_model_callback=answer(n)) for n, d in DESKS.items() if n != "none"]

def with_llm():
    return LlmAgent(name="front_desk", model=LLM, sub_agents=specialists(),
                    instruction="Hand the request over to the desk that handles it. If none of the desks handles it, do not hand it over. Reply only: none.",
                    generate_content_config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="low")))

def with_decflow():
    """The same front desk with the plugin. Its own model is never called."""
    return with_llm(), [DecflowPlugin(otherwise="None of our desks handles that.")]
