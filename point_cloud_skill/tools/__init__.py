"""Tool specs, implementations and the prompt-facing tool reference.

```python
from point_cloud_skill.tools import ToolRegistry, promptdoc
reg = ToolRegistry.default("T1", edit=False)    # specs() covers every track; the engine gates track/edit
eng = Engine(store, Renderer(), reg, run_dir, track="T1", edit=False)
print(promptdoc.render(reg))                    # section F for the registry's track and edit flag
```

Every protocol tool is available, including ``select.grow`` and ``candidate.propose``'s ``region``.
``UNAVAILABLE`` lists tools whose backend is missing (none now).
"""

from point_cloud_skill.tools import promptdoc
from point_cloud_skill.tools.registry import IMPLEMENTATIONS, UNAVAILABLE, ToolEnv, ToolRegistry
from point_cloud_skill.tools.specs import PROMPT_META, TOOL_SPECS, PromptMeta

__all__ = ["IMPLEMENTATIONS", "PROMPT_META", "TOOL_SPECS", "UNAVAILABLE", "PromptMeta", "ToolEnv", "ToolRegistry",
           "promptdoc"]
