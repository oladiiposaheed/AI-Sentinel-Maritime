# from typing import Any
# from langchain_core.messages import HumanMessage, ToolMessage
# from ninja import Router
# from ninja.errors import HttpError

# from backend_agentic.graph import build_single_agent_graph
# from backend_agentic.schemas import AgentRunRequest, AgentRunResponse, AgentTraceEvent


# # --- Router & Graph Init ---
# # Isolate agentic routes; compile graph once at import
# router = Router(tags=['agentic-single'])
# _compiled_graph = build_single_agent_graph()


# # --- Trace & Answer Parser ---
# def _extract_trace_and_answer(messages: list[Any]) -> tuple[str, list[AgentTraceEvent]]:
#     # Collect tool call trace events from message history
#     trace: list[AgentTraceEvent] = []
#     for idx, msg in enumerate(messages):
#         tool_calls = getattr(msg, 'tool_tools', None) or []
#         for tc in tool_calls:
#             trace.append(
#                 AgentTraceEvent(
#                     index=idx,
#                     type='tool_call',
#                     tool=tc.get('name'),
#                     args=tc.get('args') if isinstance(tc.get('args'), dict) else {},
#                 )
#             )

#     # Pull trimmed text from final message
#     final_answer = ''
#     if messages:
#         last_content = getattr(messages[-1], 'content', '')
#         final_answer = (
#             last_content.strip()
#             if isinstance(last_content, str)
#             else str(last_content).strip()
#         )
#         return final_answer, trace


# # --- Graph Run Endpoint ---
# @router.post('/graph/run', response=AgentRunResponse)
# def run_singl_agent(request, payload: AgentRunRequest):
#     '''
#     Run the Phase 1 single autonomous LangGraph agent on a maritime compliance prompt.
#     '''
#     # Reject blank prompts with 400
#     cleaned_prompt = payload.prompt.strip()
#     if not cleaned_prompt:
#         raise HttpError(400, 'Prompt must not be empty.')

#     # Invoke graph and map runtime errors to 500
#     try:
#         result_state = _compiled_graph.invoke(
#             {'messages': [HumanMessage(content=cleaned_prompt)]}
#         )
#     except Exception as e:
#         raise HttpError(500, f'LangGraph execution failed: {e}')

#     # Format and return final answer and trace
#     messages = result_state.get('messages', [])
#     answer, trace = _extract_trace_and_answer(messages)
#     return AgentRunResponse(
#         answer=answer or 'No final response generated.',
#         trace=trace,
#     )