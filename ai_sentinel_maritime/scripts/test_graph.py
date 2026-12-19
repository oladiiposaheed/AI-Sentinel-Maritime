from pathlib import Path
import sys
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / '.env', override=True)

from services.compliance_graph import LANGGRAPH_AVAILABLE, run_compliance_graph


def main() -> None:
    '''Verify LangGraph execution on a sample maritime compliance question.'''
    print('LangGraph Available:', LANGGRAPH_AVAILABLE)
    result = run_compliance_graph(
        question='What waiver conditions apply to foreign-owned vessels in cabotage trade?',
        vessel_class='tanker',
        detection_context={'detected_class': 'tanker', 'confidence': 0.92},
        top_k=4,
    )
    print('Grounded:', result['grounded'])
    print('Retrieved Chunks:', result['retrieved_chunks'])
    print('Citations:', result['citations'])
    print('Answer Preview:', result['answer'][:240].replace('\n', ' '))


if __name__ == '__main__':
    main()