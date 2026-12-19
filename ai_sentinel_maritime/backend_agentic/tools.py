# import httpx
# from langchain_core.tools import tool
# from backend_agentic.config import get_agentic_config


# @tool
# def search_maritime_regulations(query: str, top_k: int = 4) -> str:
#     '''
#     Search Nigerian maritime compliance records (Cabotage Act 2003, NIMASA Act 2007, 
#     Merchant Shipping Act 2007) for statutory rules,
#     licensing, waivers, safety, or enforcement provisions.
#     '''
    
#     # Load compliance endpoint URL and timeout from isolated agentic config
#     cfg = get_agentic_config()
    
#     try:
#         # Query existing compliance retrieval endpoint without altering its behavior
#         with httpx.Client(timeout=cfg.request_timeout) as client:
#             resp = client.post(
#                 cfg.compliance_api_url,
#                 json={'query': query, 'top_k': top_k},
#             )
#             resp.raise_for_status()
#             data = resp.json()
            
#         # Extract grounded text answer from common response keys
#         answer = data.get('answer') or data.get('briefing') or ''
#         cleaned = str(answer).strip()
#         return cleaned if cleaned else 'No matching regulatory passage returned.'
#     except Exception as e:
#         return 'Regulatory lookup failed ({e}). State clearly that live regulatory retrieval was unavailable.'
    
# @tool
# def compute_cabotage_surcharge(gross_earnings: float, rate: float = 0.02) -> str:
#     '''
#     Calculate the Cabotage surcharge (default 2% = 0.02) on gross earnings 
#     for coastal trade operations when a numeric amount is provided.
#     '''
    
#     if gross_earnings <= 0:
#         return 'Gross earnings must be greater than zero to compute a surcharge.'
    
#     # Compute surcharge amount and return formatted figures
    
#     surcharge = gross_earnings * rate
#     return (
#         f'Gross earning: {gross_earnings:.2f} | '
#         f'Rate: {rate * 100:.1f}% | '
#         f'Calculated surcharge: {surcharge:.2f}'
#     )
    
# @tool
# def audit_cabotage_pillars(
#     wholly_nigerian_owned: bool,
#     nigerian_crewed: bool,
#     built_in_nigeria: bool,
#     has_waiver_or_licence: bool = False
# ) -> str:
#     '''
#     Audit vessel compliance across the three statutory Cabotage pillars 
#     (ownership, crew, build) and check whether a waiver or licence is indicated.
#     '''
    
#     # Track which statutory requirements are not met
#     gaps: list[str] = []
#     if not wholly_nigerian_owned:
#         gaps.append('wholly Nigerian ownership')
#     if not nigerian_crewed:
#         gaps.append('wholly Nigerian crew')
#     if not built_in_nigeria:
#         gaps.append('built/registered in Nigeria as required')
        
#     if not gaps:
#         return 'All three statutory Cabotage pillars (ownership, crew, build) are satisfied.'
    
#     # Note whether waiver/licence status was indicated for follow-up rule verification
#     waiver_status = (
#         'Waiver or licence indicated; verify statutory eligibility, fees, and scope.'
#         if has_waiver_or_licence
#         else 'No waiver or licence indicated; potential Cabotage restriction requiring verification.'
#     )
    
#     return f"Gaps identified: {', '.join(gaps)}, {waiver_status}"

# # Export tool list for binding to the LangGraph agent node and ToolNode
# AGENT_TOOLS = [
#     search_maritime_regulations,
#     compute_cabotage_surcharge,
#     audit_cabotage_pillars,
# ]
    
