import json
from typing import Any
from langchain_core.prompts import ChatPromptTemplate
from services.schemas import PdfSourceChunk

SYSTEM_PROMPT = '''You are NIMASA Sentinel's maritime compliance and triage assistant.
Your job is to give accurate, verifiable compliance guidance grounded in the retrieved PDF chunks and any supplied vessel detection context.

Strict Grounding Rules:
1. Rely ONLY on facts explicitly stated in the Retrieved PDF Context.
2. NEVER output inline filenames, page numbers, chunk headers, or passage tags in your response. The system will automatically attach the sources.
3. Do NOT include a "Sources", "References", or "Citations" section. Stop generating text immediately after your final sentence.
4. If the retrieved PDF chunks are empty or do not contain enough information, state clearly what the loaded documents do not state rather than guessing.
5. When Vessel Detection Context is provided alongside a compliance question, summarize the detected observation first, then map only matching compliance rules found in the PDF context.
6. Keep responses concise, structured, and actionable for maritime monitoring officers.'''

HUMAN_PROMPT = '''Officer Query:
{query}

Vessel Detection Context:
{detection_context}

Retrieved PDF Context:
{context}'''

def build_rag_prompt() -> ChatPromptTemplate:
    '''Build the grounded chat prompt template used by MaritimeRagChain.'''
    return ChatPromptTemplate.from_messages(
        [
            ('system', SYSTEM_PROMPT),
            ('human', HUMAN_PROMPT),
        ]
    )

def format_detection_context(detection_context: dict[str, Any] | str | None) -> str:
    '''Format vessel detection metadata or text into a deterministic prompt block.'''
    if detection_context is None:
        return 'None provided.'
    if isinstance(detection_context, str):
        cleaned = ' '.join(detection_context.split()).strip()
        return cleaned if cleaned else 'None provided.'
    if not detection_context:
        return 'None provided.'

    lines: list[str] = []
    for key, value in detection_context.items():
        if isinstance(value, (dict, list)):
            formatted_val = json.dumps(value, ensure_ascii=True)
        else:
            formatted_val = str(value).strip()
        lines.append(f'- {key}: {formatted_val}')
    return '\n'.join(lines)

def format_pdf_context(chunks: list[PdfSourceChunk]) -> str:
    '''Format retrieved PdfSourceChunk objects for the prompt.'''
    if not chunks:
        return 'No matching PDF chunks retrieved.'

    formatted_blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        cleaned_content = ' '.join((chunk.content or '').split()).strip()
        if not cleaned_content:
            continue
        # The backend uses these tags internally, but the LLM is strictly told NOT to output them
        header = f'[Context Block {idx}]'
        formatted_blocks.append(f'{header}\n{cleaned_content}')

    return '\n\n---\n\n'.join(formatted_blocks) if formatted_blocks else 'No non-empty PDF chunks retrieved.'