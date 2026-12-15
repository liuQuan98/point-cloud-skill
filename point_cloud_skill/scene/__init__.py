"""Scene core: versioned SceneState, single-writer SceneStore, commands, undo, snapshots, synthetic fixtures.

```python
store = SceneStore(fixtures.make("boxes3"), seed=0)
store.state                  # SceneView (implements contracts.SceneState); read-only arrays
store.commit(cmd)            # CommitResult; payloads documented in point_cloud_skill.scene.store
store.snapshot(path); SceneStore.restore(path)
store.history                # list[CommitRecord]
```
"""

from point_cloud_skill.scene import fixtures
from point_cloud_skill.scene.loaded import LoadedScene
from point_cloud_skill.scene.snapshot import atomic_write_npz
from point_cloud_skill.scene.store import (
    GEOMETRY_KINDS,
    MEMBERSHIP_KINDS,
    CommitRecord,
    SceneStore,
    SceneView,
    compute_fingerprint,
)

__all__ = ["GEOMETRY_KINDS", "MEMBERSHIP_KINDS", "CommitRecord", "LoadedScene", "SceneStore", "SceneView",
           "atomic_write_npz", "compute_fingerprint", "fixtures"]
