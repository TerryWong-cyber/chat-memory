"""Builds the chat-turn LangGraph and binds services to nodes."""

from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from .nodes import (
    GraphDeps,
    compose_node,
    compress_node,
    extract_node,
    generate_node,
    recall_node,
    route_after_update,
    update_stm_node,
)
from .state import ChatState


def build_graph(deps: GraphDeps):
    """Wire the linear graph with a conditional compression branch at the end."""
    graph = StateGraph(ChatState)

    graph.add_node("recall", partial(recall_node, deps=deps))
    graph.add_node("compose", compose_node)
    graph.add_node("generate", partial(generate_node, deps=deps))
    graph.add_node("extract", partial(extract_node, deps=deps))
    graph.add_node("update_stm", partial(update_stm_node, deps=deps))
    graph.add_node("compress", partial(compress_node, deps=deps))

    graph.add_edge(START, "recall")
    graph.add_edge("recall", "compose")
    graph.add_edge("compose", "generate")
    graph.add_edge("generate", "extract")
    graph.add_edge("extract", "update_stm")
    graph.add_conditional_edges(
        "update_stm",
        route_after_update,
        {"compress": "compress", "end": END},
    )
    graph.add_edge("compress", END)

    return graph.compile()
