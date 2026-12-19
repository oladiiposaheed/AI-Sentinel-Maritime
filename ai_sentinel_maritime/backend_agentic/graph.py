# from typing import Literal
# from langchain_core.messages import SystemMessage
# from langchain_groq import ChatGroq
# from langgraph.graph import END, START, MessagesState, StateGraph
# from langgraph.prebuilt import ToolNode, tools_condition

# from backend_agentic.config import get_agentic_config
# from backend_agentic.tools import AGENT_TOOLS


# # --- LLM & Fallback Setup ---
# def _build_llm_with_tools():
#     # Load API key and prioritized models; bind tools to primary model
#     cfg = get_agentic_config()
#     primary_llm = ChatGroq(
#         model=cfg.chat_models[0],
#         api_key=cfg.groq_api_key,
#         temperature=0,
#     ).bind_tools(AGENT_TOOLS)

#     # Chain backup models when multiple models are configured
#     if len(cfg.chat_models) > 1:
#         fallback_llms = [
#             ChatGroq(
#                 model=model_name,
#                 api_key=cfg.groq_api_key,
#                 temperature=0,
#             ).bind_tools(AGENT_TOOLS)
#             for model_name in cfg.chat_models[1:]
#         ]
#         return primary_llm.with_fallbacks(fallback_llms)

#     return primary_llm


# # --- Graph Builder ---
# def build_single_agent_graph():
#     # Initialize tool-bound LLM and maritime compliance system prompt
#     llm_with_tools = _build_llm_with_tools()
#     system_message = SystemMessage(
#         content=(
#             'You are an autonomous maritime compliance assistant covering the '
#             'Cabotage Act 2003, NIMASA Act 2007, and Merchant Shipping Act 2007. '
#             'Decide which tools to invoke dynamically—including calling multiple tools '
#             'or running follow-up lookups—and ground your final response strictly in '
#             'retrieved tool results without inventing facts.'
#         )
#     )

#     # --- Graph Nodes & Routing ---
#     def agent_node(state: MessagesState):
#         # Run model with system instructions and conversation history
#         messages = [system_message] + list(state['messages'])
#         ai_message = llm_with_tools.invoke(messages)
#         return {'messages': [ai_message]}

#     def route_after_agent(state: MessagesState) -> Literal['tools', '__end__']:
#         # Branch to tools if requested, else terminate
#         return tools_condition(state)

#     # --- StateGraph Compilation ---
#     # Wire ReAct loop: START -> agent <-> tools -> END
#     graph_builder = StateGraph(MessagesState)
#     graph_builder.add_node('agent', agent_node)
#     graph_builder.add_node('tools', ToolNode(AGENT_TOOLS))

#     graph_builder.add_edge(START, 'agent')
#     graph_builder.add_conditional_edges(
#         'agent',
#         route_after_agent,
#         {'tools': 'tools', '__end__': END},
#     )
#     graph_builder.add_edge('tools', 'agent')

#     return graph_builder.compile()