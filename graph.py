from langgraph.graph import StateGraph, END
from agents import (
    AgentState,
    orchestrator_node,
    retrieval_node,
    summarizer_node,
    insight_node,
    qa_responder_node,
)


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------
def _route(state: AgentState):
    """Determines which branch(es) to run after the orchestrator."""
    query = state.get("query", "")
    if query == "ANALYZE":
        return ["summarizer", "insight"]   # parallel branches
    return ["retrieval"]                   # QA path


def _join_node(state: AgentState):
    """No-op convergence node – LangGraph merges state before calling this."""
    print("Graph: all branches converged.")
    return {}


# ---------------------------------------------------------------------------
# Build StateGraph
# ---------------------------------------------------------------------------
workflow = StateGraph(AgentState)

workflow.add_node("orchestrator", orchestrator_node)
workflow.add_node("retrieval",    retrieval_node)
workflow.add_node("summarizer",   summarizer_node)
workflow.add_node("insight",      insight_node)
workflow.add_node("qa_responder", qa_responder_node)
workflow.add_node("join",         _join_node)

workflow.set_entry_point("orchestrator")

# Conditional fan-out from orchestrator
workflow.add_conditional_edges(
    "orchestrator",
    _route,
    {
        "summarizer": "summarizer",
        "insight":    "insight",
        "retrieval":  "retrieval",
    },
)

# Analysis branches → join
workflow.add_edge("summarizer", "join")
workflow.add_edge("insight",    "join")

# QA branch → QA responder → join
workflow.add_edge("retrieval",    "qa_responder")
workflow.add_edge("qa_responder", "join")

# Terminate
workflow.add_edge("join", END)

call_analyzer_graph = workflow.compile()


# ---------------------------------------------------------------------------
# Public interface helpers
# ---------------------------------------------------------------------------
def run_analysis(transcript_text: str, transcript_name: str) -> dict:
    """Run the parallel Summarizer + Insight analysis workflow."""
    return call_analyzer_graph.invoke(AgentState(
        query="ANALYZE",
        transcript_name=transcript_name,
        transcript_text=transcript_text,
        retrieved_chunks=[],
        summary="",
        action_items=[],
        sentiment="",
        tags=[],
        response="",
        errors=[],
    ))


def run_qa(query: str, transcript_name: str) -> dict:
    """Run the Retrieval → QA Responder workflow for a user question."""
    return call_analyzer_graph.invoke(AgentState(
        query=query,
        transcript_name=transcript_name,
        transcript_text="",
        retrieved_chunks=[],
        summary="",
        action_items=[],
        sentiment="",
        tags=[],
        response="",
        errors=[],
    ))
