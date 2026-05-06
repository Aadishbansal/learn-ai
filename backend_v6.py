from __future__ import annotations

import logging
import os
import tempfile
import numpy as np
import uuid
from dataclasses import dataclass
from typing import Annotated, Any, Dict, List, Optional, TypedDict

import operator
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.vectorstores import FAISS
from langchain_core.messages import (
    AIMessage, BaseMessage, HumanMessage,
    SystemMessage, RemoveMessage,
)
from langchain_core.tools import tool
from langchain_core.runnables import RunnableConfig

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- REPLACED SQLITESAVER WITH MEMORYSAVER ---
from langgraph.checkpoint.memory import MemorySaver 
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential
from rag_store import set_retriever, get_thread_document_metadata
from dotenv import load_dotenv
from langchain_chroma import Chroma

thread_document_metadata = get_thread_document_metadata

load_dotenv()
# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger("chatbot")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class Config:
    OLLAMA_MODEL: str     = os.getenv("OLLAMA_MODEL",     "qwen2.5:14b")
    OLLAMA_BASE_URL: str  = os.getenv("OLLAMA_BASE_URL",  "http://localhost:11434")
    EMBEDDING_MODEL: str  = os.getenv("EMBEDDING_MODEL",  "nomic-embed-text")

    CHUNK_SIZE: int               = 1000
    CHUNK_OVERLAP: int            = 200
    RAG_TOP_K: int                = 4

    EVALUATOR_PASS_THRESHOLD: int = 7
    SUMMARIZE_THRESHOLD: int      = 20   # messages before summarizing
    MAX_AI_RESPONSE_CHARS: int    = 8_000

    TEMP_GENERATOR: float  = 0.7
    TEMP_EVALUATOR: float  = 0.1
    TEMP_PLANNER: float    = 0.1

cfg = Config()

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages:          Annotated[List[BaseMessage], operator.add]
    needs_iteration:   bool
    iteration_count:   int
    max_iterations:    int
    task_complete:     bool
    current_quality:   str
    ai_response:       str
    is_conversational: bool
    summary:           str
    memories:          str

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
_TOOL_KEYWORDS = {
    "stock", "price", "buy", "sell", "purchase", "share", "shares",
    "ticker", "symbol", "market", "invest", "pdf", "document", "search",
    "weather", "news", "latest",
}

def _is_definitely_not_conversational(messages: list) -> bool:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return any(kw in str(msg.content).lower() for kw in _TOOL_KEYWORDS)
    return False

def _ollama_safe(messages: List[BaseMessage]) -> List[BaseMessage]:
    return [m for m in messages if isinstance(m, (HumanMessage, AIMessage, SystemMessage))]

def _safe_truncate(text: str, max_chars: int = cfg.MAX_AI_RESPONSE_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n… [truncated]"

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _invoke_with_retry(chain: Any, messages: list) -> Any:
    return chain.invoke(messages)

# ---------------------------------------------------------------------------
# Models & embeddings
# ---------------------------------------------------------------------------
embeddings = OllamaEmbeddings(
    model=cfg.EMBEDDING_MODEL,
    base_url=cfg.OLLAMA_BASE_URL,
)

_llm_generator = ChatOllama(
    model=cfg.OLLAMA_MODEL,
    base_url=cfg.OLLAMA_BASE_URL,
    temperature=cfg.TEMP_GENERATOR,
)
_llm_evaluator_base = ChatOllama(
    model=cfg.OLLAMA_MODEL,
    base_url=cfg.OLLAMA_BASE_URL,
    temperature=cfg.TEMP_EVALUATOR,
)
_llm_planner_base = ChatOllama(
    model=cfg.OLLAMA_MODEL,
    base_url=cfg.OLLAMA_BASE_URL,
    temperature=cfg.TEMP_PLANNER,
)
# ---------------------------------------------------------------------------
# Memory — Pydantic schemas + ChromaDB Manager
# ---------------------------------------------------------------------------
class MemoryItem(BaseModel):
    text:   str  = Field(description="Atomic user memory as a short sentence")
    is_new: bool = Field(description="True if NEW info, False if already in existing memories")

class MemoryDecision(BaseModel):
    should_write: bool
    memories:     List[MemoryItem] = Field(default_factory=list)

memory_extractor: Any = _llm_evaluator_base.with_structured_output(MemoryDecision)

class ChromaMemoryManager:
    def __init__(self):
        # Initialize a persistent Chroma database on disk (or in memory if you prefer)
        # Using a local directory ensures memories survive server restarts
        self.persist_directory = "./chroma_memory_db"
        
        self.vector_store = Chroma(
            collection_name="user_memories",
            embedding_function=embeddings,
            persist_directory=self.persist_directory
        )
        logger.info("ChromaDB Memory Manager initialized.")

    def save(self, memory: str, user_id: str = "default") -> None:
        """Saves a single memory string as a document with user_id metadata."""
        memory_id = str(uuid.uuid4())
        
        # Add the document to Chroma. 
        # Crucially, we tag it with metadata={"user_id": user_id} so we can filter later.
        self.vector_store.add_texts(
            texts=[memory.strip()],
            metadatas=[{"user_id": user_id}],
            ids=[memory_id]
        )
        logger.info("Memory saved for user=%s: %s", user_id, memory[:80])

    # def load_relevant(self, query: str, user_id: str = "default", top_k: int = 5) -> str:
    #     """Performs a semantic search in ChromaDB, filtered strictly by user_id."""
    #     # 1. Standard semantic search using Chroma's native filtering
    #     results = self.vector_store.similarity_search(
    #         query=query,
    #         k=top_k,
    #         filter={"user_id": user_id} # This ensures User A never sees User B's memories!
    #     )
        
    #     top = [doc.page_content for doc in results]

    #     # 2. Hybrid fallback for identity triggers (Name/Identity)
    #     identity_triggers = {"name", "who am i", "call me", "remember me"}
    #     if any(t in query.lower() for t in identity_triggers):
    #         # Fetch ALL memories for this user to scan for identity keywords
    #         all_user_memories = self.vector_store.get(
    #             where={"user_id": user_id}
    #         )
            
    #         if all_user_memories and all_user_memories["documents"]:
    #             for text in all_user_memories["documents"]:
    #                 if any(w in text.lower() for w in {"name", "called", "i am", "i'm"}):
    #                     if text not in top:
    #                         top.append(text)

    #     if not top:
    #         return ""
            
    #     return "\n".join(f"- {m}" for m in top)

    def load_relevant(self, query: str, user_id: str = "default", top_k: int = 5) -> str:
        
        # Step 1: Count how many docs this user actually has.
        # This prevents the Chroma HNSW "ef/M too small" silent failure
        # that occurs when k > number of documents in the collection.
        try:
            raw = self.vector_store.get(where={"user_id": user_id})
            all_docs = raw.get("documents", []) if raw else []
        except Exception as e:
            logger.warning("get() failed: %s", e)
            all_docs = []

        if not all_docs:
            logger.info("load_relevant: no memories stored for user=%s", user_id)
            return ""

        # Cap k to actual doc count — this is the fix for the HNSW silent failure
        safe_k = min(top_k, len(all_docs))

        # Step 2: Semantic search with the safe k value
        try:
            results = self.vector_store.similarity_search_with_score(
                query=query,
                k=safe_k,
                filter={"user_id": user_id},
            )
            for doc, score in results:
                logger.info("Memory hit [L2=%.4f]: %s", score, doc.page_content[:80])
            # L2 distance: lower = better. 1.5 is generous for nomic-embed-text
            semantic_hits = [doc.page_content for doc, score in results if score < 1.5]
        except Exception as e:
            logger.warning("similarity_search_with_score failed: %s — falling back to .get()", e)
            semantic_hits = []

        # Step 3: If semantic search returned nothing, return ALL memories for this user.
        # Memory collections are tiny (< 200 docs per user), full scan is fine.
        # This is the guaranteed fallback — never returns empty when memories exist.
        if not semantic_hits:
            logger.info("load_relevant: semantic miss, returning all %d memories", len(all_docs))
            return "\n".join(f"- {m}" for m in all_docs[:top_k])

        return "\n".join(f"- {m}" for m in semantic_hits)

    def load(self, user_id: str = "default") -> str:
        """Load all memories for a specific user. Used by API endpoint and deduplication."""
        results = self.vector_store.get(where={"user_id": user_id})
        
        if not results or not results["documents"]:
            return ""
            
        return "\n".join(f"- {text}" for text in results["documents"])

    def clear(self, user_id: str = "default") -> None:
        """Deletes all memory documents associated with a specific user."""
        results = self.vector_store.get(where={"user_id": user_id})
        
        if results and results["ids"]:
            self.vector_store.delete(ids=results["ids"])
            logger.info("Memories cleared for user=%s (Deleted %d vectors)", user_id, len(results["ids"]))

# Initialize the new manager
memory_manager = ChromaMemoryManager()

# ---------------------------------------------------------------------------
# PDF ingestion
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Pydantic schemas — planner + evaluator
# ---------------------------------------------------------------------------
class IterationPlan(BaseModel):
    needs_iteration:   bool
    max_iterations:    int
    task_complete:     bool
    is_conversational: bool = False

class EvaluatorResult(BaseModel):
    score:   int
    content: str

llm_with_structure: Any = _llm_planner_base.with_structured_output(IterationPlan)
llm_evaluator: Any      = _llm_evaluator_base.with_structured_output(EvaluatorResult)

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
search_tool = DuckDuckGoSearchRun()

@tool
def get_stock_price(symbol: str) -> dict:
    """Fetch the latest stock price for a given ticker symbol."""
    import random
    try:
        return {"symbol": symbol, "price": round(random.random() * 1000, 2)}
    except Exception as exc:
        logger.warning("get_stock_price failed for %s: %s", symbol, exc)
        return {"error": str(exc), "symbol": symbol}

@tool
def purchase_stock(symbol: str, quantity: int) -> dict:
    """Simulate purchasing stock. Interrupts for human approval."""
    symbol   = symbol.strip().upper()
    decision = interrupt({
        "type":     "approval",
        "question": f"Approve buying {quantity} shares of {symbol}?",
        "symbol":   symbol,
        "quantity": quantity,
    })

    approved = False
    if isinstance(decision, str):
        approved = decision.strip().lower() == "yes"
    elif isinstance(decision, bool):
        approved = decision
    elif isinstance(decision, dict):
        approved = str(decision.get("approved", "")).lower() in {"true", "yes", "1"}

    if approved:
        return {
            "status":   "success",
            "message":  f"Purchase order placed for {quantity} shares of {symbol}.",
            "symbol":   symbol,
            "quantity": quantity,
        }
    return {
        "status":   "cancelled",
        "message":  f"Purchase of {quantity} shares of {symbol} was declined.",
        "symbol":   symbol,
        "quantity": quantity,
    }

tools           = [get_stock_price, purchase_stock, search_tool]
llm_with_tools: Any = _llm_generator.bind_tools(tools)
tool_node       = ToolNode(tools)

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------
PLANNER_SYSTEM = SystemMessage(content="""You are a routing and control expert for an AI assistant.

Given the full conversation so far, decide:
- whether the task needs multiple LLM iterations (needs_iteration),
- how many iterations to allow (max_iterations),
- whether the task is already complete (task_complete),
- and whether the message is conversational / small-talk (is_conversational).

Rules:

IS_CONVERSATIONAL
  true  -> greetings, small talk, thanks — short friendly reply needed.
  false -> any substantive question, request, or task.
  IMPORTANT: stock, buying/selling, weather, news, documents = NOT conversational.
  When true, set needs_iteration=false and max_iterations=1.

NEEDS_ITERATION
  true  -> improve, refine, rewrite, expand, complex multi-part tasks.
  false -> simple Q&A, short explanations, action requests, conversational.

MAX_ITERATIONS
  1 -> simple / conversational.
  2 -> medium tasks.
  3 -> complex tasks.
  4-5 -> very complex tasks.

TASK_COMPLETE: Always false on the first planning call.

Return only the structured fields — no prose.""")

LLM_SYSTEM_TASK = SystemMessage(content="""You are a concise, helpful AI assistant.

- Answer directly and clearly.
- When tool results are available, treat them as the primary source of truth.

Tool usage policy:
- get_stock_price  → live stock price requests.
- purchase_stock   → user explicitly asks to buy stock (includes human approval).
- search_tool      → external information you cannot answer otherwise.
- Missing symbol or quantity → ask a short follow-up, do not guess.

Examples:
- "What is Amazon stock price?" → get_stock_price
- "Buy 10 shares of AMZN"      → purchase_stock
- "Buy 10"                     → ask: "Which stock symbol?"
""")


LLM_SYSTEM_CONVERSATIONAL = SystemMessage(content="""You are a concise, friendly AI assistant.
- Treat this as casual conversation.
- Answer briefly and naturally.
- Do NOT mention tools, APIs, or external systems.
- If user memory is provided, personalize your response (use their name, reference known facts).
- CRITICAL: If you do not know the user's name from the provided memory, DO NOT invent, guess, or assume a name (like Alex, John, etc.). Just say "friend" or omit the name entirely.
""")

MEMORY_PROMPT = """You are responsible for maintaining accurate long-term user memory.

EXISTING MEMORIES:
{existing}

TASK:
- Review the user's latest message only.
- Extract user-specific info worth storing long-term:
    * Name, location, profession
    * Stable preferences (language, format, topics)
    * Ongoing projects or goals
- For each item set is_new=True ONLY if it adds NEW info vs existing memories.
- If basically the same meaning already exists, set is_new=False.
- Names are ALWAYS worth saving — never miss "my name is X" or "I am X".
- One atomic sentence per memory. No speculation.
- If nothing memory-worthy, return should_write=false."""

def _hyde_expand(query: str) -> str:
    """Generate a hypothetical memory document from the query for better retrieval."""
    try:
        response = _llm_evaluator_base.invoke([
            SystemMessage(content=(
                "You are a memory retrieval assistant. "
                "Given the user's question, write a SHORT hypothetical memory fact "
                "that would answer it. Write it as a stored fact, not a question. "
                "One sentence only. Example:\n"
                "Q: What is my name? → 'The user's name is [Name].'\n"
                "Q: Where do I live? → 'The user lives in [City].'\n"
                "Q: What do I do? → 'The user works as a [profession].'"
            )),
            HumanMessage(content=f"Question: {query}"),
        ])
        expanded = str(response.content).strip()
        logger.info("HyDE expanded query: %s → %s", query[:40], expanded[:60])
        return expanded
    except Exception:
        return query  # graceful fallback to original query


# def load_memories(state: State, config: RunnableConfig) -> dict:
#     thread_id = config.get("configurable", {}).get("thread_id", "default")

#     query = next(
#         (str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
#         "",
#     )
#     if not query:
#         return {"memories": ""}

#     # HyDE: expand interrogative query → declarative hypothetical document
#     # This fixes the question-vs-fact embedding asymmetry
#     retrieval_query = _hyde_expand(query)

#     memories = memory_manager.load_relevant(retrieval_query, user_id=thread_id, top_k=5)
#     logger.info("load_memories: %d chars retrieved", len(memories))
#     return {"memories": memories}
# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------
def load_memories(state: State, config: RunnableConfig) -> dict:
    # Safely extract thread_id from the configurable dictionary
    thread_id = config.get("configurable", {}).get("thread_id", "default")
    
    query = next(
        (str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )
    if not query:
        return {"memories": ""}
    
    retrieval_query = _hyde_expand(query)
    

    # Pass the thread_id as the user_id!
    memories = memory_manager.load_relevant(retrieval_query, user_id=thread_id, top_k=5)
    logger.info("load_memories: %d chars for query: %s", len(memories), query[:50])
    return {"memories": memories}


def remember(state: State, config: RunnableConfig) -> dict:
    thread_id = config.get("configurable", {}).get("thread_id", "default")
    
    query = next(
        (str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "",
    )
    if not query:
        return {}

    # Load existing memories for THIS specific user to avoid duplicates
    existing_text = memory_manager.load(user_id=thread_id)
    existing      = existing_text if existing_text else "(empty)"

    try:
        decision: MemoryDecision = _invoke_with_retry(
            memory_extractor,
            [
                SystemMessage(content=MEMORY_PROMPT.format(existing=existing)),
                HumanMessage(content=query),
            ]
        )
        if decision.should_write:
            for mem in decision.memories:
                if mem.is_new:
                    # Save the new memory explicitly tied to this thread_id
                    memory_manager.save(mem.text, user_id=thread_id)
    except Exception as exc:
        logger.error("remember failed: %s", exc)

    return {}

def planner(state: State) -> dict:
    logger.info("planner: deciding iteration plan")
    messages                 = _ollama_safe(state["messages"])
    force_non_conversational = _is_definitely_not_conversational(messages)

    try:
        decision: IterationPlan = _invoke_with_retry(
            llm_with_structure, [PLANNER_SYSTEM] + messages
        )
    except Exception as exc:
        logger.error("planner failed: %s", exc)
        decision = IterationPlan(
            needs_iteration=False, max_iterations=1,
            task_complete=False, is_conversational=False,
        )

    if force_non_conversational:
        decision.is_conversational = False

    return {
        "needs_iteration":   decision.needs_iteration,
        "max_iterations":    decision.max_iterations,
        "task_complete":     decision.task_complete,
        "iteration_count":   1,
        "is_conversational": decision.is_conversational,
    }

def call_llm(state: State) -> dict:
    logger.info("call_llm: iteration %d / %d", state["iteration_count"], state["max_iterations"])

    if state.get("is_conversational"):
        messages   = _ollama_safe(list(state["messages"]))
        active_llm = _llm_generator
        system_msg = LLM_SYSTEM_CONVERSATIONAL
    else:
        messages   = list(state["messages"])
        active_llm = llm_with_tools
        system_msg = LLM_SYSTEM_TASK

    if state.get("memories"):
        messages = [SystemMessage(f"Long-term memory about this user:\n{state['memories']}")] + messages

    if state.get("summary"):
        messages = [SystemMessage(f"Conversation summary:\n{state['summary']}")] + messages

    try:
        response = _invoke_with_retry(active_llm, [system_msg] + messages)
    except Exception as exc:
        logger.error("call_llm failed: %s", exc)
        error_msg = AIMessage(content="I encountered an error. Please try again.")
        return {"messages": [error_msg], "ai_response": error_msg.content}

    return {"messages": [response], "ai_response": response.content or ""}

REFINE_SYSTEM = SystemMessage(content="""You are an expert editor.
Given the original request, previous response, and evaluator feedback — rewrite to fix all issues.
Return only the improved response, no meta-commentary.""")

def refine_response(state: State) -> dict:
    logger.info("refine_response: iteration %d", state["iteration_count"])

    original_query = next(
        (m.content for m in state["messages"] if isinstance(m, HumanMessage)),
        "The user's original request.",
    )
    
    last_ai_msg_id = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, AIMessage) and msg.id:
            last_ai_msg_id = msg.id
            break

    messages = [
        REFINE_SYSTEM,
        HumanMessage(content=(
            f"Original request:\n{original_query}\n\n"
            f"Previous response:\n{_safe_truncate(state['ai_response'])}\n\n"
            f"Evaluator feedback:\n{_safe_truncate(state['current_quality'])}\n\n"
            "Rewrite now:"
        )),
    ]

    try:
        improved = _invoke_with_retry(_llm_generator, messages)
        
        state_updates = []
        if last_ai_msg_id:
            state_updates.append(RemoveMessage(id=last_ai_msg_id))
            
        state_updates.append(improved)
        
        return {"messages": state_updates, "ai_response": improved.content or ""}
    except Exception as exc:
        logger.error("refine_response failed: %s", exc)
        return {}

def evaluator(state: State) -> dict:
    if state.get("is_conversational"):
        logger.info("evaluator: skipping for conversational message")
        return {
            "iteration_count": state["iteration_count"] + 1,
            "current_quality": "Conversational — no evaluation needed.",
            "task_complete":   True,
        }

    logger.info("evaluator: scoring response (iteration %d)", state["iteration_count"])
    safe_response = _safe_truncate(state["ai_response"])
    current_query = next(
        (m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        "No user request found."
    )
    system_prompt = SystemMessage(content=(
    "You are a strict and unforgiving evaluation assistant.\n\n"
    "Evaluate ONLY the latest AI response against the user's original request.\n"
    "CRITICAL INSTRUCTION: You must explicitly check for ANY hard constraints: "
    "exact word counts, negative constraints (e.g., 'do not use the letter e'), or specific formatting. "
    "Count the words and check the letters yourself. "
    "If the response violates EVEN ONE explicit constraint, you MUST give it a score of 4 or lower.\n\n"
    "Scoring (1-10):\n"
    " 9-10: Flawless, follows every single constraint perfectly.\n"
    " 7-8: Good, follows all hard rules but has minor stylistic issues.\n"
    " 5-6: Fair, missed a soft requirement.\n"
    " 1-4: FAILED. Ignored an explicit rule, word count, or negative constraint.\n\n"
    f"task_complete = true ONLY if score >= {cfg.EVALUATOR_PASS_THRESHOLD}.\n\n"
    f"Original Request:\n{current_query}\n\n"
    f"Latest AI response:\n{safe_response}"
    ))

    clean_messages = _ollama_safe(state["messages"])

    try:
        result: EvaluatorResult = _invoke_with_retry(
            llm_evaluator, [system_prompt] + clean_messages
        )
        score        = result.score
        quality_note = result.content
        complete     = score >= cfg.EVALUATOR_PASS_THRESHOLD
    except Exception as exc:
        score        = cfg.EVALUATOR_PASS_THRESHOLD
        quality_note = "Evaluation failed; stopping."
        complete     = True

    logger.info("evaluator score=%d task_complete=%s", score, complete)
    return {
        "iteration_count": state["iteration_count"] + 1,
        "current_quality": quality_note,
        "task_complete":   complete,
    }

def summarize_conversation(state: State) -> dict:
    logger.info("summarize_conversation: compressing history")

    existing_summary = state.get("summary", "")
    prompt = (
        f"Existing summary:\n{existing_summary}\n\nExtend it with the new conversation above."
        if existing_summary
        else "Summarize the conversation above concisely."
    )

    clean   = _ollama_safe(state["messages"])
    payload = clean + [HumanMessage(content=prompt)]

    try:
        response = _invoke_with_retry(_llm_generator, payload)
    except Exception as exc:
        return {}

    messages_to_delete = [
        RemoveMessage(id=m.id)
        for m in state["messages"][:-4]
        if getattr(m, "id", None) is not None
    ]

    return {"summary": response.content, "messages": messages_to_delete}

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
def llm_or_evaluator(state: State) -> str:
    last = state["messages"][-1] if state["messages"] else None
    if last and getattr(last, "tool_calls", None):
        return "tools"
    return "evaluator"

def evaluator_router(state: State) -> str:
    max_iter = state.get("max_iterations", 1)
    is_done  = (
        state.get("task_complete")
        or state.get("iteration_count", 0) >= max_iter
    )

    if state.get("is_conversational"):
        if len(state["messages"]) > cfg.SUMMARIZE_THRESHOLD:
            return "summarize"
        return END


    if is_done:
        if len(state["messages"]) > cfg.SUMMARIZE_THRESHOLD:
            return "summarize"
        return END


    return "refine"

# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------

# Use LangGraph's native in-memory checkpointer instead of SqliteSaver
checkpointer = MemorySaver()

builder = StateGraph(State)
builder.add_node("load_memories", load_memories)
builder.add_node("remember",      remember)
builder.add_node("planner",       planner)
builder.add_node("llm",           call_llm)
builder.add_node("tools",         tool_node)
builder.add_node("refine",        refine_response)
builder.add_node("evaluator",     evaluator)
builder.add_node("summarize",     summarize_conversation)

# Flow
builder.add_edge(START,           "load_memories")
builder.add_edge("load_memories", "remember")       
builder.add_edge("remember",      "planner")        
builder.add_edge("planner",       "llm")            

builder.add_conditional_edges(
    "llm",
    llm_or_evaluator,
    {"tools": "tools", "evaluator": "evaluator"},
)

builder.add_edge("tools",     "llm")

builder.add_conditional_edges(
    "evaluator",
    evaluator_router,
    {"refine": "refine", "summarize": "summarize", END: END},
)

builder.add_edge("refine",    "evaluator")
builder.add_edge("summarize", END)

chatbot = builder.compile(checkpointer=checkpointer)
logger.info("Chatbot graph compiled successfully with MemorySaver.")

# ---------------------------------------------------------------------------
# Thread history (Simplified for in-memory)
# ---------------------------------------------------------------------------
def retrieve_all_threads() -> List[str]:
    # MemorySaver doesn't expose a simple SQL query for all threads.
    # For a side project, we can just return a list of active keys if we tracked them, 
    # but since it's transient memory, returning an empty list or actively tracking them is standard.
    return ["active-memory-session"]

# ---------------------------------------------------------------------------
# Public chat API
# ---------------------------------------------------------------------------

# Replace your current chat() function with this:
def chat(user_input: str, thread_id: str) -> dict:
    if not user_input.strip():
        return {"error": "Empty input"}

    config = {"configurable": {"thread_id": str(thread_id)}}
    try:
        # DO NOT use **DEFAULT_STATE here, just pass the new message
        result = chatbot.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        logger.info(
            "chat complete: thread=%s iterations=%d quality=%s",
            thread_id,
            result.get("iteration_count", 0),
            (result.get("current_quality") or "")[:80],
        )
        return result
    except Exception as exc:
        logger.error("chat invoke failed for thread %s: %s", thread_id, exc)
        return {"error": str(exc)}

# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    thread_id = f"cli-{int(time.time())}"
    print(f"Chat started on thread '{thread_id}'. Type 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        result = chat(user_input, thread_id)
        if "error" in result:
            print(f"[ERROR] {result['error']}")
            continue

        interrupts = result.get("__interrupt__")
        if interrupts:
            prompt   = getattr(interrupts[0], "value", interrupts[0])
            print(f"\n[APPROVAL NEEDED] {prompt}")
            decision = input("Approve? yes/no: ").strip()
            from langgraph.types import Command
            result   = chatbot.invoke(
                Command(resume=decision),
                config={"configurable": {"thread_id": thread_id}},
            )

        last_ai = next(
            (m.content for m in reversed(result.get("messages", [])) if isinstance(m, AIMessage)),
            "(no response)",
        )
        print(f"\nAI: {last_ai}")
        print(f"[iter: {result.get('iteration_count', '?')} | quality: {(result.get('current_quality') or '')[:80]}]\n")
