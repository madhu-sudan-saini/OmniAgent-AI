"""Test configuration.

Provides lightweight stubs for optional heavy dependencies so unit tests can run
in minimal environments (e.g., when langchain/langgraph aren't installed).
"""

from __future__ import annotations

import sys
import types


def _ensure_module(name: str) -> types.ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


def _stub_langchain_core() -> None:
    try:
        import langchain_core  # noqa: F401
        return
    except Exception:
        pass

    lc = _ensure_module("langchain_core")
    messages = _ensure_module("langchain_core.messages")

    class BaseMessage:  # minimal placeholder
        def __init__(self, content: str = "", **kwargs):
            self.content = content
            self.additional_kwargs = kwargs

    class HumanMessage(BaseMessage):
        pass

    class SystemMessage(BaseMessage):
        pass

    messages.BaseMessage = BaseMessage
    messages.HumanMessage = HumanMessage
    messages.SystemMessage = SystemMessage
    lc.messages = messages

    # language_models.chat_models.BaseChatModel stub
    lm = _ensure_module("langchain_core.language_models")
    chat_models = _ensure_module("langchain_core.language_models.chat_models")

    class BaseChatModel:
        pass

    chat_models.BaseChatModel = BaseChatModel
    lm.chat_models = chat_models
    lc.language_models = lm


def _stub_langgraph() -> None:
    try:
        import langgraph  # noqa: F401
        return
    except Exception:
        pass

    lg = _ensure_module("langgraph")
    graph = _ensure_module("langgraph.graph")

    END = "__end__"

    class StateGraph:
        def __init__(self, _state_type):
            self.nodes = {}
            self.edges = []
            self.entry = None

        def add_node(self, name, fn):
            self.nodes[name] = fn

        def set_entry_point(self, name):
            self.entry = name

        def add_edge(self, a, b):
            self.edges.append((a, b))

        def add_conditional_edges(self, name, router, mapping):
            self.edges.append((name, router, mapping))

        def compile(self, checkpointer=None):
            # Minimal runnable compiled graph for tests.
            graph_self = self

            class Compiled:
                def invoke(self, state, config=None):
                    current = graph_self.entry
                    visited = 0
                    while current and current != END and visited < 50:
                        node_fn = graph_self.nodes[current]
                        state = node_fn(state)
                        # find next edge
                        next_node = None
                        for edge in graph_self.edges:
                            if len(edge) == 2:
                                a, b = edge
                                if a == current:
                                    next_node = b
                                    break
                            else:
                                a, router, mapping = edge
                                if a == current:
                                    choice = router(state)
                                    next_node = mapping.get(choice, END)
                                    break
                        current = next_node
                        visited += 1
                    return state

            return Compiled()

    graph.StateGraph = StateGraph
    graph.END = END
    lg.graph = graph

    checkpoint = _ensure_module("langgraph.checkpoint")
    memory = _ensure_module("langgraph.checkpoint.memory")

    class MemorySaver:
        pass

    memory.MemorySaver = MemorySaver
    checkpoint.memory = memory
    lg.checkpoint = checkpoint


def _stub_pydantic_settings() -> None:
    try:
        import pydantic_settings  # noqa: F401
        return
    except Exception:
        pass

    mod = _ensure_module("pydantic_settings")
    try:
        from pydantic import BaseModel
    except Exception:
        # If pydantic isn't available either, create a tiny shim.
        class BaseModel:  # type: ignore
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)
    import os

    class BaseSettings(BaseModel):
        model_config = {}

        def __init__(self, **kwargs):
            env_vals = {}
            fields = getattr(self.__class__, "model_fields", {})
            for name in fields.keys():
                env_key = name.upper()
                if env_key in os.environ and name not in kwargs:
                    env_vals[name] = os.environ[env_key]
            merged = {**env_vals, **kwargs}
            super().__init__(**merged)

    def SettingsConfigDict(**kwargs):
        return dict(**kwargs)

    mod.BaseSettings = BaseSettings
    mod.SettingsConfigDict = SettingsConfigDict


_stub_langchain_core()
_stub_langgraph()
_stub_pydantic_settings()
