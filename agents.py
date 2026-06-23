# import os
# import json
# import time
# import random
# from typing import Annotated, TypedDict, List, Dict, Any

# # Use the new google.genai SDK
# from google import genai as google_genai
# from google.genai import types as genai_types
# from groq import Groq

# import config
# from ingestion import query_transcript

# # ---------------------------------------------------------------------------
# # 1.  State schema  (Annotated reducer on 'errors' allows parallel writes)
# # ---------------------------------------------------------------------------
# def _merge_lists(left: List[str], right: List[str]) -> List[str]:
#     """Reducer that merges two lists – used so parallel nodes can both append errors."""
#     return (left or []) + (right or [])


# class AgentState(TypedDict):
#     query: str                                      # "ANALYZE" or a QA question
#     transcript_name: str                            # Active transcript filename
#     transcript_text: str                            # Full raw transcript
#     retrieved_chunks: List[str]                     # Chunks from vector store
#     summary: str                                    # Executive summary
#     action_items: List[str]                         # Structured action items
#     sentiment: str                                  # Positive / Negative / Neutral
#     tags: List[str]                                 # Category tags
#     response: str                                   # QA answer or repeat-call notes
#     # Annotated reducer lets parallel nodes write to 'errors' without conflict
#     errors: Annotated[List[str], _merge_lists]


# # ---------------------------------------------------------------------------
# # 2.  Retry wrapper with exponential back-off (handles 429 / quota errors)
# # ---------------------------------------------------------------------------
# def call_llm_with_retry(llm_func, *args, max_retries: int = 5,
#                         initial_backoff: float = 2.0, **kwargs):
#     backoff = initial_backoff
#     for attempt in range(max_retries):
#         try:
#             return llm_func(*args, **kwargs)
#         except Exception as e:
#             err = str(e).lower()
#             is_rate = any(k in err for k in
#                           ("429", "resourceexhausted", "rate limit", "quota", "limit exceeded"))
#             if is_rate and attempt < max_retries - 1:
#                 sleep_for = backoff + random.uniform(0, 1)
#                 print(f"Rate-limit hit – retrying in {sleep_for:.1f}s "
#                       f"(attempt {attempt + 1}/{max_retries})")
#                 time.sleep(sleep_for)
#                 backoff *= 2
#             else:
#                 raise
#     raise RuntimeError("LLM request failed after maximum retries.")


# # ---------------------------------------------------------------------------
# # 3.  Central LLM router (Gemini → Groq fallback)
# # ---------------------------------------------------------------------------
# def call_llm(prompt: str, system_instruction: str = "") -> str:
#     """Call the best available LLM and return raw text response."""
#     # gemini_key = config.get_gemini_api_key()
#     # if gemini_key:
#     #     try:
#     #         client = google_genai.Client(api_key=gemini_key)

#     #         def _run_gemini():
#     #             full_prompt = f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
#     #             response = client.models.generate_content(
#     #                 model="gemini-1.5-flash",
#     #                 contents=full_prompt,
#     #                 config=genai_types.GenerateContentConfig(
#     #                     response_mime_type="application/json",
#     #                 ),
#     #             )
#     #             return response.text

#     #         return call_llm_with_retry(_run_gemini)
#     #     except Exception as e:
#     #         print(f"Gemini failed: {e} – trying Groq fallback...")

#     groq_key = config.get_groq_api_key()
#     if groq_key:
#         try:
#             client = Groq(api_key=groq_key)

#             def _run_groq():
#                 completion = client.chat.completions.create(
#                     model="llama-3.1-8b-instant",
#                     messages=[
#                         {"role": "system", "content": system_instruction},
#                         {"role": "user", "content": prompt},
#                     ],
#                     response_format={"type": "json_object"},
#                 )
#                 return completion.choices[0].message.content

#             return call_llm_with_retry(_run_groq)
#         except Exception as e:
#             raise RuntimeError(f"Groq also failed: {e}") from e

#     raise ValueError("No valid API key found for Gemini or Groq.")


# # ---------------------------------------------------------------------------
# # 4.  JSON helpers
# # ---------------------------------------------------------------------------
# def _clean_json(raw: str) -> str:
#     """Strip markdown fences that some models add despite instructions."""
#     text = raw.strip()
#     if text.startswith("```"):
#         lines = text.splitlines()
#         lines = lines[1:] if lines[0].startswith("```") else lines
#         if lines and lines[-1].strip() == "```":
#             lines = lines[:-1]
#         text = "\n".join(lines).strip()
#     if text.startswith("json\n"):
#         text = text[5:].strip()
#     return text


# def _parse_json(raw: str) -> Dict[str, Any]:
#     cleaned = _clean_json(raw)
#     try:
#         return json.loads(cleaned)
#     except json.JSONDecodeError:
#         # Attempt a lenient recovery: find the first '{...}' block
#         start = cleaned.find("{")
#         end = cleaned.rfind("}") + 1
#         if start != -1 and end > start:
#             return json.loads(cleaned[start:end])
#         raise


# # ---------------------------------------------------------------------------
# # 5.  Agent nodes
# # ---------------------------------------------------------------------------
# def orchestrator_node(state: AgentState) -> Dict[str, Any]:
#     """Reads query; downstream routing is handled by the conditional edge."""
#     print("Orchestrator Node running...")
#     return {"query": state.get("query", "ANALYZE"), "errors": []}


# def retrieval_node(state: AgentState) -> Dict[str, Any]:
#     """Queries ChromaDB using local embeddings; returns relevant text chunks."""
#     print("Retrieval Agent running...")
#     query = state.get("query", "")
#     transcript_name = state.get("transcript_name", "")
#     if not query or not transcript_name:
#         return {"retrieved_chunks": [], "errors": ["Missing query or transcript for retrieval"]}
#     try:
#         chunks = query_transcript(query, transcript_name, k=4)
#         print(f"  Retrieved {len(chunks)} chunks.")
#         return {"retrieved_chunks": chunks, "errors": []}
#     except Exception as e:
#         return {"retrieved_chunks": [], "errors": [f"Retrieval error: {e}"]}


# def summarizer_node(state: AgentState) -> Dict[str, Any]:
#     """Generates an executive summary and structured action items via LLM."""
#     print("Summarizer Agent running...")
#     transcript = state.get("transcript_text", "")
#     if not transcript:
#         return {"summary": "No transcript text provided.", "action_items": [], "errors": []}

#     system_instruction = (
#         "You are an expert call-centre summariser. "
#         "Respond ONLY with a raw JSON object – no markdown, no filler text.\n"
#         'Schema: {"summary": "<concise executive summary>", '
#         '"action_items": ["<item>", ...]}'
#     )
#     prompt = f"Analyse this call transcript and produce the summary and action items:\n\n{transcript}"

#     try:
#         parsed = _parse_json(call_llm(prompt, system_instruction))
#         return {
#             "summary": parsed.get("summary", ""),
#             "action_items": parsed.get("action_items", []),
#             "errors": [],
#         }
#     except Exception as e:
#         return {
#             "summary": f"Error generating summary: {e}",
#             "action_items": [],
#             "errors": [f"Summarizer error: {e}"],
#         }


# def insight_node(state: AgentState) -> Dict[str, Any]:
#     """Detects sentiment, category tags, and repeat-call signals."""
#     print("Insight Agent running...")
#     transcript = state.get("transcript_text", "")
#     if not transcript:
#         return {"sentiment": "Neutral", "tags": [], "response": "", "errors": []}

#     system_instruction = (
#         "You are an expert customer-experience analyst. "
#         "Respond ONLY with a raw JSON object – no markdown, no filler text.\n"
#         'Schema: {"sentiment": "Positive|Negative|Neutral", '
#         '"tags": ["Technical Support","Complaint","Sales","Billing","Repeat Call","Product Feedback"], '
#         '"is_repeat_call": true|false, '
#         '"repeat_call_reason": "<reason or empty string>"}'
#     )
#     prompt = (
#         "Analyse this call transcript for sentiment, category tags, and repeat-call signals:\n\n"
#         f"{transcript}"
#     )

#     try:
#         parsed = _parse_json(call_llm(prompt, system_instruction))
#         tags: List[str] = parsed.get("tags", [])
#         is_repeat: bool = parsed.get("is_repeat_call", False)
#         reason: str = parsed.get("repeat_call_reason", "")

#         if is_repeat and "Repeat Call" not in tags:
#             tags.append("Repeat Call")

#         repeat_detail = f"Repeat Call: {'Yes' if is_repeat else 'No'}"
#         if is_repeat and reason:
#             repeat_detail += f" | Root cause: {reason}"

#         return {
#             "sentiment": parsed.get("sentiment", "Neutral"),
#             "tags": tags,
#             "response": repeat_detail,
#             "errors": [],
#         }
#     except Exception as e:
#         return {
#             "sentiment": "Neutral",
#             "tags": [],
#             "response": "",
#             "errors": [f"Insight error: {e}"],
#         }


# def qa_responder_node(state: AgentState) -> Dict[str, Any]:
#     """Answers user questions using retrieved chunks as grounding context."""
#     print("QA Responder Agent running...")
#     query = state.get("query", "")
#     chunks = state.get("retrieved_chunks", [])
#     if not chunks:
#         return {
#             "response": "No relevant context found in the vector database for this question.",
#             "errors": [],
#         }

#     context = "\n---\n".join(chunks)
#     system_instruction = (
#         "You are a helpful call-audit assistant. "
#         "Use only the provided transcript context to answer the question. "
#         "Respond ONLY with a raw JSON object – no markdown, no filler text.\n"
#         'Schema: {"answer": "<detailed answer>", "quotes": ["<direct quote>", ...]}'
#     )
#     prompt = f"Context extracted from call transcript:\n{context}\n\nQuestion: {query}"

#     try:
#         parsed = _parse_json(call_llm(prompt, system_instruction))
#         answer = parsed.get("answer", "")
#         quotes = parsed.get("quotes", [])
#         formatted = answer
#         if quotes:
#             formatted += "\n\n**Key Quotes:**\n" + "\n".join(f'> *"{q}"*' for q in quotes)
#         return {"response": formatted, "errors": []}
#     except Exception as e:
#         return {
#             "response": f"Error generating QA response: {e}",
#             "errors": [f"QA Responder error: {e}"],
#         }


import os
import json
import time
import random
import logging
from typing import Annotated, TypedDict, List, Dict, Any

# Use the new google.genai SDK
from google import genai as google_genai
from google.genai import types as genai_types
from groq import Groq

import config
from ingestion import query_transcript

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("RAG_MultiAgent")

# ---------------------------------------------------------------------------
# 1.  State schema  (Annotated reducer on 'errors' allows parallel writes)
# ---------------------------------------------------------------------------
def _merge_lists(left: List[str], right: List[str]) -> List[str]:
    """Reducer that merges two lists – used so parallel nodes can both append errors."""
    return (left or []) + (right or [])


class AgentState(TypedDict):
    query: str                                      # "ANALYZE" or a QA question
    transcript_name: str                            # Active transcript filename
    transcript_text: str                            # Full raw transcript
    retrieved_chunks: List[str]                     # Chunks from vector store
    summary: str                                    # Executive summary
    action_items: List[str]                         # Structured action items
    sentiment: str                                  # Positive / Negative / Neutral
    tags: List[str]                                 # Category tags
    response: str                                   # QA answer or repeat-call notes
    # Annotated reducer lets parallel nodes write to 'errors' without conflict
    errors: Annotated[List[str], _merge_lists]


# ---------------------------------------------------------------------------
# 2.  Retry wrapper with exponential back-off (handles 429 / quota errors)
# ---------------------------------------------------------------------------
def call_llm_with_retry(llm_func, *args, max_retries: int = 5,
                        initial_backoff: float = 2.0, **kwargs):
    backoff = initial_backoff
    for attempt in range(max_retries):
        try:
            return llm_func(*args, **kwargs)
        except Exception as e:
            err = str(e).lower()
            is_rate = any(k in err for k in
                          ("429", "resourceexhausted", "rate limit", "quota", "limit exceeded"))
            if is_rate and attempt < max_retries - 1:
                sleep_for = backoff + random.uniform(0, 1)
                logger.warning(
                    f"Rate-limit hit – retrying in {sleep_for:.1f}s "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                time.sleep(sleep_for)
                backoff *= 2
            else:
                logger.error(f"LLM call failed definitively on attempt {attempt + 1}: {e}")
                raise
    raise RuntimeError("LLM request failed after maximum retries.")


# ---------------------------------------------------------------------------
# 3.  Central LLM router (Gemini → Groq fallback)
# ---------------------------------------------------------------------------
def call_llm(prompt: str, system_instruction: str = "") -> str:
    """Call the best available LLM and return raw text response."""
    # gemini_key = config.get_gemini_api_key()
    # if gemini_key:
    #     try:
    #         client = google_genai.Client(api_key=gemini_key)

    #         def _run_gemini():
    #             full_prompt = f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
    #             response = client.models.generate_content(
    #                 model="gemini-1.5-flash",
    #                 contents=full_prompt,
    #                 config=genai_types.GenerateContentConfig(
    #                     response_mime_type="application/json",
    #                 ),
    #             )
    #             return response.text

    #         return call_llm_with_retry(_run_gemini)
    #     except Exception as e:
    #         logger.warning(f"Gemini failed: {e} – trying Groq fallback...")

    groq_key = config.get_groq_api_key()
    if groq_key:
        try:
            logger.info("Routing request to Groq backend...")
            client = Groq(api_key=groq_key)

            def _run_groq():
                completion = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": prompt},
                    ],
                    response_format={"type": "json_object"},
                )
                return completion.choices[0].message.content

            return call_llm_with_retry(_run_groq)
        except Exception as e:
            logger.critical(f"Groq execution failure: {e}")
            raise RuntimeError(f"Groq also failed: {e}") from e

    logger.critical("Execution halted: Missing valid credential payload for Gemini and Groq.")
    raise ValueError("No valid API key found for Gemini or Groq.")


# ---------------------------------------------------------------------------
# 4.  JSON helpers
# ---------------------------------------------------------------------------
def _clean_json(raw: str) -> str:
    """Strip markdown fences that some models add despite instructions."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:] if lines[0].startswith("```") else lines
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if text.startswith("json\n"):
        text = text[5:].strip()
    return text


def _parse_json(raw: str) -> Dict[str, Any]:
    cleaned = _clean_json(raw)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Standard JSON extraction failed. Attempting regex/bracket recovery extraction...")
        # Attempt a lenient recovery: find the first '{...}' block
        start = cleaned.find("{")
        end = cleaned.rfind("}") + 1
        if start != -1 and end > start:
            return json.loads(cleaned[start:end])
        logger.error("JSON payload recovery failed completely.")
        raise


# ---------------------------------------------------------------------------
# 5.  Agent nodes
# ---------------------------------------------------------------------------
def orchestrator_node(state: AgentState) -> Dict[str, Any]:
    """Reads query; downstream routing is handled by the conditional edge."""
    logger.info("Initializing Orchestrator Node routing evaluation...")
    return {"query": state.get("query", "ANALYZE"), "errors": []}


def retrieval_node(state: AgentState) -> Dict[str, Any]:
    """Queries ChromaDB using local embeddings; returns relevant text chunks."""
    logger.info("Activating Retrieval Agent...")
    query = state.get("query", "")
    transcript_name = state.get("transcript_name", "")
    if not query or not transcript_name:
        logger.error("Retrieval Agent processing blocked due to structural gaps in input fields.")
        return {"retrieved_chunks": [], "errors": ["Missing query or transcript for retrieval"]}
    try:
        chunks = query_transcript(query, transcript_name, k=4)
        logger.info(f"Retrieval completed. Fetched {len(chunks)} local context chunks from ChromaDB.")
        return {"retrieved_chunks": chunks, "errors": []}
    except Exception as e:
        logger.error(f"Retrieval Agent lifecycle exception: {e}")
        return {"retrieved_chunks": [], "errors": [f"Retrieval error: {e}"]}


def summarizer_node(state: AgentState) -> Dict[str, Any]:
    """Generates an executive summary and structured action items via LLM."""
    logger.info("Activating Summarizer Agent workflow...")
    transcript = state.get("transcript_text", "")
    if not transcript:
        logger.warning("Summarizer processing omitted: payload text stream is blank.")
        return {"summary": "No transcript text provided.", "action_items": [], "errors": []}

    system_instruction = (
        "You are an expert call-centre summariser. "
        "Respond ONLY with a raw JSON object – no markdown, no filler text.\n"
        'Schema: {"summary": "<concise executive summary>", '
        '"action_items": ["<item>", ...]}'
    )
    prompt = f"Analyse this call transcript and produce the summary and action items:\n\n{transcript}"

    try:
        parsed = _parse_json(call_llm(prompt, system_instruction))
        logger.info("Summarizer runtime completed successfully.")
        return {
            "summary": parsed.get("summary", ""),
            "action_items": parsed.get("action_items", []),
            "errors": [],
        }
    except Exception as e:
        logger.error(f"Summarizer node exception encountered: {e}")
        return {
            "summary": f"Error generating summary: {e}",
            "action_items": [],
            "errors": [f"Summarizer error: {e}"],
        }


def insight_node(state: AgentState) -> Dict[str, Any]:
    """Detects sentiment, category tags, and repeat-call signals."""
    logger.info("Activating Insight Agent diagnostics...")
    transcript = state.get("transcript_text", "")
    if not transcript:
        logger.warning("Insight node diagnostic skipped: raw data stream is empty.")
        return {"sentiment": "Neutral", "tags": [], "response": "", "errors": []}

    system_instruction = (
        "You are an expert customer-experience analyst. "
        "Respond ONLY with a raw JSON object – no markdown, no filler text.\n"
        'Schema: {"sentiment": "Positive|Negative|Neutral", '
        '"tags": ["Technical Support","Complaint","Sales","Billing","Repeat Call","Product Feedback"], '
        '"is_repeat_call": true|false, '
        '"repeat_call_reason": "<reason or empty string>"}'
    )
    prompt = (
        "Analyse this call transcript for sentiment, category tags, and repeat-call signals:\n\n"
        f"{transcript}"
    )

    try:
        parsed = _parse_json(call_llm(prompt, system_instruction))
        tags: List[str] = parsed.get("tags", [])
        is_repeat: bool = parsed.get("is_repeat_call", False)
        reason: str = parsed.get("repeat_call_reason", "")

        if is_repeat and "Repeat Call" not in tags:
            tags.append("Repeat Call")

        repeat_detail = f"Repeat Call: {'Yes' if is_repeat else 'No'}"
        if is_repeat and reason:
            repeat_detail += f" | Root cause: {reason}"

        logger.info(f"Insight execution completed. Target Sentiment: {parsed.get('sentiment')}.")
        return {
            "sentiment": parsed.get("sentiment", "Neutral"),
            "tags": tags,
            "response": repeat_detail,
            "errors": [],
        }
    except Exception as e:
        logger.error(f"Insight node evaluation failure: {e}")
        return {
            "sentiment": "Neutral",
            "tags": [],
            "response": "",
            "errors": [f"Insight error: {e}"],
        }


def qa_responder_node(state: AgentState) -> Dict[str, Any]:
    """Answers user questions using retrieved chunks as grounding context."""
    logger.info("Activating QA Responder Agent context compilation...")
    query = state.get("query", "")
    chunks = state.get("retrieved_chunks", [])
    if not chunks:
        logger.warning("QA context block is empty. Aborting extraction loop.")
        return {
            "response": "No relevant context found in the vector database for this question.",
            "errors": [],
        }

    context = "\n---\n".join(chunks)
    system_instruction = (
        "You are a helpful call-audit assistant. "
        "Use only the provided transcript context to answer the question. "
        "Respond ONLY with a raw JSON object – no markdown, no filler text.\n"
        'Schema: {"answer": "<detailed answer>", "quotes": ["<direct quote>", ...]}'
    )
    prompt = f"Context extracted from call transcript:\n{context}\n\nQuestion: {query}"

    try:
        parsed = _parse_json(call_llm(prompt, system_instruction))
        answer = parsed.get("answer", "")
        quotes = parsed.get("quotes", [])
        formatted = answer
        if quotes:
            formatted += "\n\n**Key Quotes:**\n" + "\n".join(f'> *"{q}"*' for q in quotes)
        logger.info("QA verification generated successfully.")
        return {"response": formatted, "errors": []}
    except Exception as e:
        logger.error(f"QA Responder runtime generation exception: {e}")
        return {
            "response": f"Error generating QA response: {e}",
            "errors": [f"QA Responder error: {e}"],
        }