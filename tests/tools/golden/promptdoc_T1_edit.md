## F. Tool reference (track T1, edit on)

Render tools return 1 image (`marked` if a proposal set is active, else `clean`); `variants:["clean","marked"]` gives 2. View `markers`: ≤8 world points `[[x,y,z],…]` drawn as magenta crosshairs `m1`…; results give each `pixel` (null: off-screen) and `occluded`.

| Tool | Args | Semantics |
|---|---|---|
| `view.preset` | `preset: "top"\|"front"\|"back"\|"left"\|"right"\|"oblique"`, `projection?: "ortho"\|"perspective"` (default ortho if top), `focus?: handle\|vector`, `radius_m?: 0.2..50`, `variants?`, `markers?` | Tightly framed view of the scene or the focus. top+ortho: plan view, +X right, +Y up, scale bar. front looks along +Y, left along +X. |
| `view.set` | `eye: vector`, `target: vector`, `up?: vector` (default [0,0,1]), `fov_v_deg?: 20..90`, `ortho_height_m?: 0.2..50`, `variants?`, `markers?`; exactly one of fov_v_deg / ortho_height_m | Absolute agent camera. |
| `view.orbit` | `d_yaw_deg?: -180..180`, `d_pitch_deg?: -80..80`, `zoom?: 0.25..4` (>1 moves closer), `variants?`, `markers?` | Orbits the agent camera about its target. |
| `view.crop` | `box?: box`, `clear?: true`, `cutaway?: "auto"\|"none"`; exactly one of box / clear | Render-only: points outside are hidden and unpickable until cleared. |
| `select.pick` | `render_id: handle`, `pixel: pixel`, `radius_px?: 0..16` (default 0) | One visible point -> prev:n with its world xyz: the hit nearest the pixel centre within the radius. No hit -> empty. |
| `select.save` | `source: "prev:n"\|"ps:n/c:k"`, `name: string`, `label?: string`, `confidence?: 0..1` | Persists as sel:n (obj:n with label). |
| `select.show` | `handles: [handle] (1..6)`, `preset?: as view.preset` | One render with these memberships in distinct tints, the rest dimmed. Keeps the agent camera; preset frames the union. |
| `candidate.propose` | `scale: "planes"\|"fine"\|"coarse"\|"components"`, `region?: box\|handle` | New immutable set ps:n (in region if given), active for marks; renders the agent view. fine: small patches; coarse: merges with children; components: connected non-planar clusters. Marks: <=12 candidates (>=50 points, >=30 visible px), most visible first. |
| `candidate.inspect` | `render_id?: handle`, `marks?: [int] (1..6)`, `handles?: [handle] (1..6)`, `mode?: "context"\|"isolated"` (default context); exactly one of render_id+marks / handles | Stats (n, size, z-range, planarity, visible fraction) + 1 highlighted close-up framing the union. |
| `candidate.children` | `handle: "ps:n/c:k"` | Finer candidates (a wall's flush parts: boards, panels); no render. |
| `select.from_candidates` | `render_id?: handle`, `marks?: [int] (1..6)`, `handles?: ["ps:n/c:k"] (1-6)`; exactly one of render_id+marks / handles | Union -> prev:n. |
| `select.grow` | `seeds: [handle]`, `negative?: [handle]`, `max_radius_m?: 0.05..5` (default 1) | Grows seeds against negatives over geometry and colour -> prev:n; may include occluded points (reported). |
| `select.combine` | `op: "union"\|"intersect"\|"subtract"`, `a: handle`, `b: handle` | -> prev:n (a op b) or status empty. |
| `select.region` | `render_id: handle`, `box?: [x0,y0,x1,y1]`, `polygon?: [pixel] (3..16)`, `snap?: "none"\|"candidates"` (default none); exactly one of box / polygon | Visible points in the shape -> prev:n. snap candidates: whole fine candidates >=60% inside (may add occluded points). |
| `measure.distance` | `a: operand`, `b: operand`, `definition: "centroid"\|"nearest"\|"box_gap"` | Metres between active points (centroids, nearest pair or AABB gap). |
| `measure.box` | `handle` | World AABB, size, centroid, n_active/n_total. |
| `measure.height` | `handle`, `reference?: "floor_fit"\|"z0"` (default floor_fit) | Height range above floor_fit (lowest large horizontal plane) or world z. |
| `relation.query` | `a: operand`, `b: operand`, `predicate: "left_of"\|"right_of"\|"in_front_of"\|"behind"\|"above"\|"below"\|"near"\|"along"`, `frame: frame`, `definition?: "centroid"\|"box"` (default centroid), `threshold_m?: 0..50`, `axis?: "+x"\|"-x"\|"+y"\|"-y"` (along only) | holds and a signed margin_m along the predicate axis (>0 iff holds). box: point extents along the axis (gap for near). along: a further along axis than b. |
| `edit.transform` | `handle: "sel:n"\|"obj:n"`, `translate?: vector`, `rotate_z_deg?: -360..360` (CCW from above), `frame?: frame` (default world), `pivot?: vector` (default membership centroid), `variants?: ["before","after"]`; at least one of translate / rotate_z_deg | Rotates about the pivot, then translates (in frame). Needs approval. 1 after image + affected_selections. |
| `edit.delete` | `handle: "sel:n"\|"obj:n"` | Deactivates the points (undoable). Needs approval. |
| `edit.undo` | `{}` | Reverts the last geometry edit. |
| `storage.delete` | `renders?: ["r:n"] (1+)\|"all"`, `scene_copy?: bool` (default false), `force?: bool` (default false); at least one of renders / scene_copy | Deletes render PNG files and/or the session's copy of the scan to save space; handles stay usable. Only files pcs wrote and recorded. The scan copy is compared with its source first; a missing or different source refuses the delete unless force is true. |
| `storage.regenerate` | `renders: ["r:n"] (1+)` | Renders deleted render files again from their records; reports each path. identical: whether the new PNG's sha256 equals the recorded one. |
| `answer.final` | `answer: string`, `grounding: [{"handle":handle,"role":"target"\|"reference"\|"other"}] (0..12)`, `confidence: 0..1`, `limitations: string`, `abstain?: bool`, `cleanup?: bool` (default false) | Saves prev/candidate handles as sel:n. Empty grounding: limitations say why. Closes the session. cleanup true: after recording, the session's renders and its scan copy are deleted (logs kept). |
