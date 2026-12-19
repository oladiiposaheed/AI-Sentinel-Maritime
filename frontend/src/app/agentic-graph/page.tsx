import LangGraphAgentView from '@/components/agentic_langgraph/LangGraphAgentView';

export const metadata = {
  title: 'Autonomous Compliance Agent | AI Sentinel Maritime',
  description: 'Phase 1 single autonomous LangGraph agent sandbox for maritime compliance.',
};

export default function AgenticGraphPage() {
  return (
    <main className="min-h-screen bg-slate-50">
      <LangGraphAgentView />
    </main>
  );
}