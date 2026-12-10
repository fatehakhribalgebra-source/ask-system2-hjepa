# Lazy exports: importing a light submodule (e.g. system2.event_memory) must not pull in torch.
_EXPORTS = {
    "PatternStream": ".patterns", "make_stream": ".patterns",
    "EngineConfig": ".goal_engine", "GoalEngine": ".goal_engine", "Reservoir": ".goal_engine",
    "EnsembleDynamics": ".goal_engine",
}


def __getattr__(name):
    if name in _EXPORTS:
        import importlib
        return getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
