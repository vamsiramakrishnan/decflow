"""app = App(name="desk", root_agent=front_desk, plugins=[DecflowPlugin()])"""
import asyncio, logging
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types
from . import ask, oversteps, request, watched

TRANSFER = "transfer_to_agent"

class DecflowPlugin(BasePlugin):
    """route: hand a request to the sub-agent whose description fits, before the agent's own model is called.
    otherwise: what to say when none fits. Without it, the agent's own model answers.
    guard: ask the user before a tool call that goes further than the request. True, or the names of the tools to watch."""

    def __init__(self, route=True, guard=True, otherwise=None, name="decflow"):
        super().__init__(name=name)
        self.route, self.guard, self.otherwise = route, guard, otherwise

    async def before_model_callback(self, *, callback_context, llm_request):
        ctx = callback_context._invocation_context
        desks = {a.name: a.description or a.name for a in ctx.agent.sub_agents}
        been_here = any(e.invocation_id == ctx.invocation_id and e.author == ctx.agent.name for e in ctx.session.events)
        if not self.route or not desks or been_here or TRANSFER not in llm_request.tools_dict:
            return None
        none = next(n for n in ("none", "none_of_them", "no_agent_fits") if n not in desks)
        try:
            found = await asyncio.to_thread(ask, "Which agent can handle this request?", desks | {none: "none of these agents handles it"}, request(_said(ctx)))
        except Exception as error:
            logging.getLogger(__name__).warning("The agent's own model decides: %s", error)
            return None
        if found["answer"] != none:
            part = types.Part(function_call=types.FunctionCall(name=TRANSFER, args={"agent_name": found["answer"]}))
        elif self.otherwise:
            part = types.Part(text=self.otherwise)
        else:
            return None
        return LlmResponse(content=types.Content(role="model", parts=[part]), custom_metadata={"decflow": found})

    async def before_tool_callback(self, *, tool, tool_args, tool_context):
        if tool.name == TRANSFER or not watched(self.guard, tool.name):
            return None
        if tool_context.tool_confirmation:
            return None if tool_context.tool_confirmation.confirmed else {"error": "The user said no to this tool call."}
        if not await asyncio.to_thread(oversteps, _said(tool_context._invocation_context), tool.name, tool_args):
            return None
        tool_context.request_confirmation(hint=f"{tool.name} may go further than you asked. Run it?")
        tool_context.actions.skip_summarization = True
        return {"error": "This tool call waits for the user's yes."}

def _said(ctx):
    texts = ("\n".join(p.text for p in e.content.parts or [] if p.text) for e in ctx.session.events if e.author == "user" and e.content)
    return [t for t in texts if t]
