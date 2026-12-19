# from typing import Any, Literal
# from ninja import Schema



# class AgentRunRequest(Schema):
    
#     # Incoming prompt from client or Next.js route
#     prompt: str
    

# class AgentTraceEvent(Schema):
    
#     # Message index in LangGraph state history
#     index: int
    
#     # Whether the event is a requested tool call or a returned tool result
#     type: Literal['tool_call', 'tool_result']
    
#     # Tool name if available
#     tool: str | None = None
    
#     # Arguments passed to the tool on a tool_call event
#     args: dict[str, Any] | None = None
    
#     # Output text returned on a tool_result event
#     content: str | None = None
    

# class AgentRunResponse(Schema):
#     # Final grounded answer produced by the agent
#     answer: str
    
#     # Ordered trace of tool invocations and tool outputs
#     trace: list[AgentTraceEvent]
    