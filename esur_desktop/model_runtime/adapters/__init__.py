"""Built-in model adapters registered with EngineRegistry on import."""

from __future__ import annotations

import os

if os.environ.get("ESUR_WORKER_MODE") != "1":
    from ..loader import EngineRegistry
    from .k4 import K4DemoAdapter, K4ModelAdapter
    from .r4_a1_optimized import R4_ENGINE_NAME, R4A1OptimizedAdapter
    from .tabular import TabularModelAdapter
    from ..flow import ENGINE, FlowAdapter

    def register_builtin_engines() -> None:
        EngineRegistry.register("tabular_bundle", TabularModelAdapter)
        EngineRegistry.register(ENGINE, FlowAdapter)
        EngineRegistry.register("k4_catboost", K4ModelAdapter)
        EngineRegistry.register("k4_demo", lambda **_kwargs: K4DemoAdapter())
        EngineRegistry.register(R4_ENGINE_NAME, R4A1OptimizedAdapter)

    register_builtin_engines()

    __all__ = [
        "TabularModelAdapter",
        "K4ModelAdapter",
        "K4DemoAdapter",
        "R4A1OptimizedAdapter",
        "R4_ENGINE_NAME",
        "register_builtin_engines",
    ]
else:
    __all__ = []
