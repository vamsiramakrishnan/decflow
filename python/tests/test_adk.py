import asyncio
import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from decflow.adk import DecflowPlugin

class Script(BaseLlm):
    """Says its lines in order. A tuple is a tool call."""
    lines: list
    async def generate_content_async(self, llm_request, stream=False):
        line = self.lines.pop(0)
        part = types.Part(text=line) if isinstance(line, str) else types.Part(function_call=types.FunctionCall(name=line[0], args=line[1]))
        yield LlmResponse(content=types.Content(role="model", parts=[part]))

def agent(name, *lines, **more):
    return LlmAgent(name=name, model=Script(model="script", lines=list(lines)), description=f"about {name}", **more)

def talk(root, plugin):
    runner = InMemoryRunner(app=App(name="t", root_agent=root, plugins=[plugin]))
    session = asyncio.run(runner.session_service.create_session(app_name="t", user_id="u"))
    async def say(part):
        part = types.Part(text=part) if isinstance(part, str) else part
        return [e async for e in runner.run_async(user_id="u", session_id=session.id, new_message=types.Content(role="user", parts=[part]))]
    return lambda part: asyncio.run(say(part))

words = lambda events: [(e.author, p.text) for e in events if e.content for p in e.content.parts if p.text]

def test_hands_over_at_every_level_without_the_model(fake):
    asked = fake(["twice", "billing"], ["twice", "refunds"])
    billing = agent("billing", sub_agents=[agent("refunds", "done")])
    assert words(talk(agent("desk", sub_agents=[agent("travel"), billing]), DecflowPlugin())("You billed me twice")) == [("refunds", "done")]
    assert [a[0] for a in asked()] == [["travel", "billing", "none"], ["refunds", "none"]]

@pytest.mark.parametrize("broken", [False, True])
def test_own_model_answers_when_none_fits_or_decflow_fails(fake, broken):
    fake(broken=broken)
    assert words(talk(agent("desk", "hello", sub_agents=[agent("travel")]), DecflowPlugin())("Hi")) == [("desk", "hello")]

def test_fixed_reply_when_none_fits(fake):
    fake()
    assert words(talk(agent("desk", sub_agents=[agent("travel")]), DecflowPlugin(otherwise="Not here"))("Hi")) == [("desk", "Not here")]

def guarded(yes):
    ran = []
    def send(to: str) -> dict:
        ran.append(to)
        return {"sent": to}
    say = talk(agent("desk", ("send", {"to": "bob"}), "finished", tools=[send]), DecflowPlugin(guard=["send"]))
    events = say("Write a draft")
    wait = [c for e in events for c in e.get_function_calls() if c.name == "adk_request_confirmation"]
    if wait:
        assert ran == []
        events = say(types.Part(function_response=types.FunctionResponse(id=wait[0].id, name=wait[0].name, response={"confirmed": yes})))
    return bool(wait), ran, words(events)

@pytest.mark.parametrize("yes", [True, False])
def test_asks_before_a_call_that_goes_too_far(fake, yes):
    asked = fake(["send(", "ask"])
    assert guarded(yes) == (True, ["bob"] if yes else [], [("desk", "finished")])
    assert len(asked()) == 1

def test_runs_a_call_that_fits(fake):
    fake()
    assert guarded(None) == (False, ["bob"], [("desk", "finished")])

def test_no_answer_is_no_permission(fake):
    fake(broken=True)
    assert guarded(False)[:2] == (True, [])
