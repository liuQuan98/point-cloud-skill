"""Scene inputs: the adapter registry and the adapters (``file``, ``scannet``, ``s3dis``, ``structured3d``,
``synthetic``). Every dataset location is passed in explicitly as ``root``.

```python
from point_cloud_skill.data import load_scene, scene_source, copy_source
scene = load_scene("scannet", "scene0011_00", root="/data/ScanNet/scans")   # LoadedScene
scene = load_scene("file", "/abs/cloud.ply")
src = scene_source("s3dis", "Area_5/office_19", root="/data/S3DIS")         # root, scene id, files read
scene = copy_source(src, "frozen/").load()                                   # same geometry from the copy
```

Datasets are read-only here: adapters only read the files :func:`scene_source` lists.
"""

from point_cloud_skill.data import file, s3dis, scannet, structured3d, synthetic  # noqa: F401  (register adapters)
from point_cloud_skill.data.adapters import (
    DatasetAdapter,
    SceneSource,
    copy_source,
    get_adapter,
    list_adapters,
    list_scenes,
    load_scene,
    register_adapter,
    scene_source,
    sha256_file,
)
from point_cloud_skill.data.ply import PlyFormatError, read_ply_vertices, read_point_ply
from point_cloud_skill.data.voxel import voxel_representatives
from point_cloud_skill.scene.loaded import LoadedScene

__all__ = ["DatasetAdapter", "LoadedScene", "PlyFormatError", "SceneSource", "copy_source", "get_adapter",
           "list_adapters", "list_scenes", "load_scene", "read_ply_vertices", "read_point_ply", "register_adapter",
           "scene_source", "sha256_file", "voxel_representatives"]
