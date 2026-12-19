// Tool invocation vs. tool output step
export type AgentStepType = 'tool_call' | 'tool_result';

// Single tool call or result in the agent run
export interface AgentExecutionStep {
  index: number;
  type: AgentStepType;
  tool?: string | null;
  args?: Record<string, unknown> | null;
  content?: string | null;
}

// --- API Response Shape ---
// Final reply with chronological tool steps
export interface AgentRunResponse {
  answer: string;
  steps: AgentExecutionStep[];
}