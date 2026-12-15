# Examples

Worked sessions for [point-cloud-skill](../SKILL.md), recorded from real `pcs` runs. Each output is one line exactly as
`pcs` printed it, except that long values are shortened with `…` and the workspace folder is shown as `/work` (the
dataset folders as `/data/...`). The agent opened the printed PNGs it needed before deciding each next step; what it
saw is described in the text between the calls.

1. [How tall is the fridge?](#how-tall-is-the-fridge) (a ScanNet scene; pick on the overview; refine a selection)
2. [How many chairs are there?](#how-many-chairs-are-there) (counting; an `empty` result; candidates in a region)
3. [A benchmark question with an observer](#a-benchmark-question-with-an-observer) (SQA3D; `view.ego`; the `ego`
   frame; `cleanup`)
4. [Recovering from STALE_RENDER after an edit](#recovering-from-stale_render-after-an-edit) (an edit; a stale
   render; the exit code)

## How tall is the fridge?

The user asks: "How tall is the fridge in scene0011_00?"

```bash
pcs start --dataset scannet --root /data/scannet/scans --scene scene0011_00
```
```json
{"obs":"o:0","session":"s-20261123-2016-0e3d","status":"ok","scene_rev":0,"scene":{"id":"scannet:scene0011_00","n_points":237360,"extent_m":[6.263,8.468,2.621],"box":{"min":[-3.459,-4.671,-0.082],"max":[2.803,3.797,2.539]},"units":"m","up":"+Z"},"result":{"agent_camera":"View 1 (r:1); view.orbit continues from it","cutaway":"Each oblique view hides the walls nearest its camera and the ceiling ('hidden'); …"},"images":[{"variant":"overview_2x2","size":[1280,956],"path":"/work/.pcs_runs/s-20261123-2016-0e3d/artifacts/first_view_o0.png","tiles":[{"render_id":"r:4","position":"top-left","origin":[0,0],"camera":{"projection":"perspective","eye":[-4.059,4.946,3.663],"target":[-0.192,1.079,-0.166],"up":[0.406,-0.406,0.819],"fov_v_deg":60.0},"camera_at":"NW","looking":"SE","hidden":"nothing"},{"render_id":"r:3","position":"top-right","origin":[640,0],"camera":{…},"camera_at":"NE","looking":"SW","hidden":"+x wall"},{"render_id":"r:1","position":"bottom-left","origin":[0,478],…},{"render_id":"r:2","position":"bottom-right","origin":[640,478],…}]}],"full":"/work/.pcs_runs/s-20261123-2016-0e3d/obs/o_0000.json"}
```

In the overview, the top-left tile `r:4` shows a kitchen along one wall and, at its left end, a tall silver box in a
wooden frame. That tile starts at the overview's top-left corner (`origin` `[0,0]`), so its pixels are the overview's
pixels. Pick a point on the box to learn where it is:

```bash
pcs act s-20261123-2016-0e3d <<'EOF'
{"tool": "select.pick", "args": {"render_id": "r:4", "pixel": [120, 150]}, "memo": "tall silver box left of the counter in r:4: the fridge?"}
EOF
```
```json
{"obs":"o:1","tool":"select.pick","status":"ok","scene_rev":0,"result":{"preview":"prev:1","render_id":"r:4","pixel":[120,150],"pick_status":"exact","point_id":48528,"xyz":[1.344,3.205,1.536],"depth_m":5.357,"n_total":1,"n_active":1,…},"created":["prev:1"],"full":"/work/.pcs_runs/s-20261123-2016-0e3d/obs/o_0001.json"}
```

The point is at x = 1.34 m, near the +x wall. Face it from 2 m away and ask for candidates in the same call:

```bash
pcs act s-20261123-2016-0e3d <<'EOF'
{"tool": "view.set", "args": {"eye": [-0.6, 3.2, 1.3], "target": [1.344, 3.2, 1.3], "fov_v_deg": 70}, "memo": "face the box from 2 m"}
{"tool": "candidate.propose", "args": {"scale": "coarse"}}
EOF
```
```json
{"obs":"o:2","status":"ok","scene_rev":0,"batch":[{"index":1,"tool":"view.set","status":"ok","result":{"render_id":"r:5","cutaway":"Cutaway: nothing hidden in this view."},"images":[{"render_id":"r:5","variant":"clean","size":[640,478],"camera":{"projection":"perspective","eye":[-0.6,3.2,1.3],"target":[1.344,3.2,1.3],"up":[0.0,0.0,1.0],"fov_v_deg":70.0},"path":"/work/.pcs_runs/s-20261123-2016-0e3d/renders/r0005_clean.png"}]},{"index":2,"tool":"candidate.propose","status":"ok","result":{"proposal_set":"ps:1","scale":"coarse","n_candidates":546,"n_primary":111,"render_id":"r:6","n_markable":28,"marks_omitted":16,"n_marked":12,"cutaway":"…","marks":"16 more candidates are visible but unmarked (max 12 per image); zoom in or crop to mark them"},"created":["ps:1"],"images":[{"render_id":"r:6","variant":"marked","size":[640,478],"camera":{…},"marks":{"1":"ps:1/c:231","2":"ps:1/c:267","3":"ps:1/c:174","4":"ps:1/c:356",…,"8":"ps:1/c:458",…},"path":"/work/.pcs_runs/s-20261123-2016-0e3d/renders/r0006_marked.png"}]}],"view":{"active":"ps:1"},"full":"/work/.pcs_runs/s-20261123-2016-0e3d/obs/o_0002.json"}
```

`r:6` shows a stainless fridge front in a wooden frame. It came out as three candidates: mark 4 (upper door), mark 2
(lower door) and mark 8 (a strip across the lower door). Inspect them and join them into one temporary selection:

```bash
pcs act s-20261123-2016-0e3d <<'EOF'
{"tool": "candidate.inspect", "args": {"render_id": "r:6", "marks": [4, 2, 8]}}
{"tool": "select.from_candidates", "args": {"render_id": "r:6", "marks": [4, 2, 8]}, "memo": "fridge front = upper door 4, lower door 2, bottom panel 8"}
EOF
```
```json
{"obs":"o:3","status":"ok","scene_rev":0,"batch":[{"index":1,"tool":"candidate.inspect","status":"ok","result":{"stats":{"ps:1/c:356":{"n":2393,"n_total":2393,"size_m":[0.072,1.014,0.847],"centroid":[1.37,3.172,1.994],"z_range":[1.588,2.435],"planarity":0.612,"visible_fraction":1.0,"tint":"orange"},"ps:1/c:267":{…,"z_range":[0.088,1.647],…,"tint":"blue"},"ps:1/c:458":{…,"tint":"magenta"}},"visible_in":"r:6","mode":"context","render_id":"r:7",…},"images":[{"render_id":"r:7","variant":"highlight",…,"path":"/work/.pcs_runs/s-20261123-2016-0e3d/renders/r0007_highlight.png"}]},{"index":2,"tool":"select.from_candidates","status":"ok","result":{"preview":"prev:2","candidates":["ps:1/c:356","ps:1/c:267","ps:1/c:458"],"n_total":6758,"n_active":6758,"bbox":{"min":[1.246,2.458,0.088],"max":[1.406,3.655,2.435]},…},"created":["prev:2"]}],"full":"/work/.pcs_runs/s-20261123-2016-0e3d/obs/o_0003.json"}
```

The highlight `r:7` shows that the orange candidate (mark 4) also covers the dark wooden panel above the doors, up to
z = 2.44 m. Only the doors are wanted, so draw a box just inside the silver doors on `r:6`:

```bash
pcs act s-20261123-2016-0e3d <<'EOF'
{"tool": "select.region", "args": {"render_id": "r:6", "box": [255, 100, 405, 440]}, "memo": "orange part 4 also covers the dark panel above the doors; take only the silver doors"}
{"tool": "select.show", "args": {"handles": ["prev:3"]}}
EOF
```
```json
{"obs":"o:4","status":"ok","scene_rev":0,"batch":[{"index":1,"tool":"select.region","status":"ok","result":{"preview":"prev:3","render_id":"r:6","region":"box","snap":"none","n_visible_px":37186,"n_total":5850,"n_active":5850,"bbox":{"min":[1.246,2.556,0.083],"max":[2.003,3.582,2.358]},…,"text":"Selected the 5850 visible points inside the box on r:6 (37186 pixels)."},"created":["prev:3"]},{"index":2,"tool":"select.show","status":"ok","result":{"render_id":"r:8",…},"images":[{"render_id":"r:8","variant":"highlight",…,"path":"/work/.pcs_runs/s-20261123-2016-0e3d/renders/r0008_highlight.png"}]}],"full":"/work/.pcs_runs/s-20261123-2016-0e3d/obs/o_0004.json"}
```

The box also caught points seen through gaps behind the doors (its `bbox` reaches x = 2.0 m). Keep only the points
that are in both the candidates and the box; `prev:2` is still usable, as it was made two calls ago:

```bash
pcs act s-20261123-2016-0e3d <<'EOF'
{"tool": "select.combine", "args": {"op": "intersect", "a": "prev:2", "b": "prev:3"}}
{"tool": "select.show", "args": {"handles": ["prev:4"]}}
EOF
```
```json
{"obs":"o:5","status":"ok","scene_rev":0,"batch":[{"index":1,"tool":"select.combine","status":"ok","result":{"preview":"prev:4","op":"intersect","a":"prev:2","b":"prev:3","n_total":5114,"n_active":5114,"bbox":{"min":[1.246,2.699,0.217],"max":[1.396,3.582,2.114]},…},"created":["prev:4"]},{"index":2,"tool":"select.show","status":"ok","result":{"render_id":"r:9","handles":{"prev:4":{"tint":"orange","n_active":5114,"n_visible":5114,"visible_fraction":1.0}},…},"images":[{"render_id":"r:9","variant":"highlight",…,"path":"/work/.pcs_runs/s-20261123-2016-0e3d/renders/r0009_highlight.png"}]}],"full":"/work/.pcs_runs/s-20261123-2016-0e3d/obs/o_0005.json"}
```

`r:9` tints exactly the two doors. Save the selection with a label and measure it:

```bash
pcs act s-20261123-2016-0e3d <<'EOF'
{"tool": "select.save", "args": {"source": "prev:4", "name": "fridge", "label": "fridge"}}
{"tool": "measure.height", "args": {"handle": "obj:1"}}
EOF
```
```json
{"obs":"o:6","status":"ok","scene_rev":0,"state_changed":true,"batch":[{"index":1,"tool":"select.save","status":"ok","result":{"saved":"obj:1","source":"prev:4","name":"fridge",…,"label":"fridge","confidence":0.5},"created":["obj:1"]},{"index":2,"tool":"measure.height","status":"ok","result":{"handle":"obj:1","reference":"floor_fit","floor":{"z_at_object":0.005,"method":"lowest large horizontal plane proposal",…},"bottom_m":0.213,"top_m":2.109,"height_m":1.897,"n_active":5114}}],"full":"/work/.pcs_runs/s-20261123-2016-0e3d/obs/o_0006.json"}
```

The doors end 2.11 m above the floor (`top_m`); the fridge stands on the floor, so that is its height. Answer:

```bash
pcs act s-20261123-2016-0e3d <<'EOF'
{"tool": "answer.final", "args": {"answer": "The fridge is about 2.1 m tall: its doors reach 2.11 m above the floor.", "grounding": [{"handle": "obj:1", "role": "target"}], "confidence": 0.75, "limitations": "The kick plate below the doors is not in the selection; the top is taken where the doors meet the panel above."}}
EOF
```
```json
{"obs":"o:7","tool":"answer.final","status":"ok","scene_rev":0,"result":{"grounding":[{"handle":"obj:1","role":"target"}],"confidence":0.75},"run_status":"FINISHED","full":"/work/.pcs_runs/s-20261123-2016-0e3d/obs/o_0007.json"}
```

Tell the user: "The fridge is about 2.1 m tall." The user asks to see how it was found:

```bash
pcs gif s-20261123-2016-0e3d
```
```json
{"session":"s-20261123-2016-0e3d","gif":["/work/.pcs_runs/s-20261123-2016-0e3d/gif/part_01.gif"]}
```

## How many chairs are there?

The user asks: "How many chairs are in the room?" The scene is a synthetic sample (no download needed).

```bash
pcs start --dataset synthetic --scene table_chairs
```
```json
{"obs":"o:0","session":"s-20261123-2017-d82f","status":"ok","scene_rev":0,"scene":{"id":"synthetic:table_chairs","n_points":25450,"extent_m":[5.0,4.0,2.5],"box":{"min":[0.0,0.0,0.0],"max":[5.0,4.0,2.5]},"units":"m","up":"+Z"},"result":{…},"images":[{"variant":"overview_2x2","size":[1280,956],"path":"/work/.pcs_runs/s-20261123-2017-d82f/artifacts/first_view_o0.png","tiles":[…]}],"full":"/work/.pcs_runs/s-20261123-2017-d82f/obs/o_0000.json"}
```

The overview shows one table with dark chairs around it in an otherwise empty room. A count needs the whole floor, so
look from above first:

```bash
pcs act s-20261123-2017-d82f <<'EOF'
{"tool": "view.preset", "args": {"preset": "top", "projection": "ortho"}, "memo": "all chairs seem to be around the one table; check the whole floor from above"}
{"tool": "candidate.propose", "args": {"scale": "components"}}
EOF
```
```json
{"obs":"o:1","status":"ok","scene_rev":0,"batch":[{"index":1,"tool":"view.preset","status":"ok","result":{"render_id":"r:5","preset":"top","projection":"ortho",…},"images":[{"render_id":"r:5","variant":"clean",…,"path":"/work/.pcs_runs/s-20261123-2017-d82f/renders/r0005_clean.png"}]},{"index":2,"tool":"candidate.propose","status":"ok","result":{"proposal_set":"ps:1","scale":"components","n_candidates":219,"n_primary":219,"render_id":"r:6","n_markable":1,"marks_omitted":0,"n_marked":1,…},"created":["ps:1"],"images":[{"render_id":"r:6","variant":"marked",…,"marks":{"1":"ps:1/c:1"},"path":"/work/.pcs_runs/s-20261123-2017-d82f/renders/r0006_marked.png"}]}],"view":{"active":"ps:1"},"full":"/work/.pcs_runs/s-20261123-2017-d82f/obs/o_0001.json"}
```

The plan view `r:6` shows nothing on the floor except the table group, and the table and the chairs touch, so they
form a single candidate (mark 1). Try to split it:

```bash
pcs act s-20261123-2017-d82f <<'EOF'
{"tool": "candidate.children", "args": {"handle": "ps:1/c:1"}, "memo": "table and chairs came out as one component; split it"}
EOF
```
```json
{"obs":"o:2","tool":"candidate.children","status":"empty","scene_rev":0,"result":{"handle":"ps:1/c:1","n_children":0,"children":[]},"full":"/work/.pcs_runs/s-20261123-2017-d82f/obs/o_0002.json"}
```

`empty` (exit code 0): a `components` set has no finer levels. Instead, look at the group from the side and propose
`coarse` candidates inside it only:

```bash
pcs act s-20261123-2017-d82f <<'EOF'
{"tool": "view.preset", "args": {"preset": "oblique", "focus": "ps:1/c:1"}}
{"tool": "candidate.propose", "args": {"scale": "coarse", "region": "ps:1/c:1"}}
EOF
```
```json
{"obs":"o:3","status":"ok","scene_rev":0,"batch":[{"index":1,"tool":"view.preset","status":"ok","result":{"render_id":"r:7",…},"images":[{"render_id":"r:7","variant":"marked",…}]},{"index":2,"tool":"candidate.propose","status":"ok","result":{"proposal_set":"ps:2","scale":"coarse","n_candidates":21,"n_primary":5,"render_id":"r:8","n_markable":5,"marks_omitted":0,"n_marked":5,…,"region":{"handle":"ps:1/c:1","n_active":6363,"n_points":6363}},"created":["ps:2"],"images":[{"render_id":"r:8","variant":"marked",…,"marks":{"1":"ps:2/c:1","2":"ps:2/c:8","3":"ps:2/c:14","4":"ps:2/c:18","5":"ps:2/c:11"},"path":"/work/.pcs_runs/s-20261123-2017-d82f/renders/r0008_marked.png"}]}],"view":{"active":"ps:2"},"full":"/work/.pcs_runs/s-20261123-2017-d82f/obs/o_0003.json"}
```

In `r:8`, mark 1 sits on the table top and marks 2 to 5 on four chair-shaped objects. Check them:

```bash
pcs act s-20261123-2017-d82f <<'EOF'
{"tool": "candidate.inspect", "args": {"render_id": "r:8", "marks": [2, 3, 4, 5]}, "memo": "1 looks like the table top; 2-5 like chairs"}
EOF
```
```json
{"obs":"o:4","tool":"candidate.inspect","status":"ok","scene_rev":0,"result":{"stats":{"ps:2/c:8":{"n":1020,"n_total":1020,"size_m":[0.457,0.45,0.95],"centroid":[2.096,1.666,0.504],"z_range":[0.0,0.95],"planarity":0.066,"visible_fraction":0.661,"tint":"orange"},"ps:2/c:14":{…,"size_m":[0.504,0.567,0.95],…},"ps:2/c:18":{…,"size_m":[0.495,0.45,0.924],…},"ps:2/c:11":{…,"size_m":[0.42,0.45,0.93],…,"visible_fraction":0.373,"tint":"yellow"}},"visible_in":"r:8","mode":"context","render_id":"r:9",…},"images":[{"render_id":"r:9","variant":"highlight",…,"path":"/work/.pcs_runs/s-20261123-2017-d82f/renders/r0009_highlight.png"}],"full":"/work/.pcs_runs/s-20261123-2017-d82f/obs/o_0004.json"}
```

`r:9` tints four separate chairs, each about 0.45 x 0.45 x 0.95 m. Ground the answer on the four candidates; the
answer saves each one as a selection (`saved_as`):

```bash
pcs act s-20261123-2017-d82f <<'EOF'
{"tool": "answer.final", "args": {"answer": "There are 4 chairs, two on each long side of the table.", "grounding": [{"handle": "ps:2/c:8", "role": "target"}, {"handle": "ps:2/c:14", "role": "target"}, {"handle": "ps:2/c:18", "role": "target"}, {"handle": "ps:2/c:11", "role": "target"}], "confidence": 0.9, "limitations": "Chair c:11 is partly hidden behind the table in r:9; the plan view r:5 shows no other furniture on the floor."}}
EOF
```
```json
{"obs":"o:5","tool":"answer.final","status":"ok","scene_rev":0,"state_changed":true,"result":{"grounding":[{"handle":"ps:2/c:8","role":"target","saved_as":"sel:1"},{"handle":"ps:2/c:14","role":"target","saved_as":"sel:2"},{"handle":"ps:2/c:18","role":"target","saved_as":"sel:3"},{"handle":"ps:2/c:11","role":"target","saved_as":"sel:4"}],"confidence":0.9},"created":["sel:1","sel:2","sel:3","sel:4"],"run_status":"FINISHED","full":"/work/.pcs_runs/s-20261123-2017-d82f/obs/o_0005.json"}
```

## A benchmark question with an observer

The user asks: "Answer SQA3D question 19 of scene0025_00." `pcs questions` lists a scene's questions with their
`idx` (shown: the one line used here, of 74):

```bash
pcs questions --bench sqa3d --questions /data/sqa3d --scene scene0025_00
```
```json
{"idx":19,"item_id":"220602009236","question":"I am lying on the couch facing the pillow. | Is there another couch to my left?"}
```

```bash
pcs start --dataset scannet --root /data/scannet/scans --scene scene0025_00 --bench sqa3d --questions /data/sqa3d --idx 19
```
```json
{"obs":"o:0","session":"s-20261123-2018-c9de","status":"ok","scene_rev":0,"scene":{"id":"scannet:scene0025_00","n_points":173392,…},"task":"Answer the question about the scene.\nUse a short noun phrase or spatial phrase, usually 1–5 words.\n…\n\nSituation: I am lying on the couch facing the pillow.\nThe observer's pose (position and facing direction) is available through view.ego and the ego frame.\nQuestion: Is there another couch to my left?","question":{"bench":"sqa3d","idx":19,"item_id":"220602009236"},"result":{"observer":{"position":[1.141,1.273,1.209],"yaw_deg":105.4,"drawn":true,"note":"The observer (the task's pose) is the cyan arrow in the small floor plan in the centre: the disc is where they stand, the arrow points where they face."},…},"images":[{"variant":"overview_2x2",…,"path":"/work/.pcs_runs/s-20261123-2018-c9de/artifacts/first_view_o0.png","tiles":[…]}],"full":"/work/.pcs_runs/s-20261123-2018-c9de/obs/o_0000.json"}
```

"To my left" is a direction of the observer, not of any picture, so look with the observer's eyes, turned 90 degrees
to the left:

```bash
pcs act s-20261123-2018-c9de <<'EOF'
{"tool": "view.ego", "args": {"d_yaw_deg": 90}, "memo": "look to the observer's left"}
EOF
```
```json
{"obs":"o:1","tool":"view.ego","status":"ok","scene_rev":0,"result":{"render_id":"r:5","ego":{"pose":{"position":[1.141,1.273,1.209],"yaw_deg":105.4},"eye":[1.141,1.273,1.581],"floor_z":-0.019,"floor":"floor_fit","heading_deg":-164.6,"pitch_deg":0.0,"text":"The observer's own view. With no yaw offset, image right is the observer's right; frame \"ego\" always uses the pose itself, not the offsets."},…},"images":[{"render_id":"r:5","variant":"clean","size":[640,478],"camera":{"projection":"perspective","eye":[1.141,1.273,1.581],"target":[-0.787,0.742,1.581],"up":[0.0,0.0,1.0],"fov_v_deg":70.0},"path":"/work/.pcs_runs/s-20261123-2018-c9de/renders/r0005_clean.png"}],"full":"/work/.pcs_runs/s-20261123-2018-c9de/obs/o_0001.json"}
```

`r:5` shows a dark couch at the bottom of the image, below a whiteboard. Propose candidates in this view to get a
handle for it:

```bash
pcs act s-20261123-2018-c9de <<'EOF'
{"tool": "candidate.propose", "args": {"scale": "coarse"}, "memo": "dark couch at the bottom of r:5"}
EOF
```
```json
{"obs":"o:2","tool":"candidate.propose","status":"ok","scene_rev":0,"result":{"proposal_set":"ps:1","scale":"coarse","n_candidates":422,…,"render_id":"r:6",…},"created":["ps:1"],"images":[{"render_id":"r:6","variant":"marked",…,"marks":{"1":"ps:1/c:1","2":"ps:1/c:48",…},"path":"/work/.pcs_runs/s-20261123-2018-c9de/renders/r0006_marked.png"}],"view":{"active":"ps:1"},"full":"/work/.pcs_runs/s-20261123-2018-c9de/obs/o_0002.json"}
```

Mark 2 sits on the couch's seat. Inspect it, and check the relation in the `ego` frame (the operand `"ego"` is the
observer's eye):

```bash
pcs act s-20261123-2018-c9de <<'EOF'
{"tool": "candidate.inspect", "args": {"render_id": "r:6", "marks": [2]}}
{"tool": "relation.query", "args": {"a": "ps:1/c:48", "b": "ego", "predicate": "left_of", "frame": "ego"}}
EOF
```
```json
{"obs":"o:3","status":"ok","scene_rev":0,"batch":[{"index":1,"tool":"candidate.inspect","status":"ok","result":{"stats":{"ps:1/c:48":{"n":8648,"n_total":8648,"size_m":[0.963,1.81,0.733],"centroid":[-1.102,1.443,0.381],"z_range":[0.0,0.734],"planarity":0.176,"visible_fraction":0.546,"tint":"orange"}},…,"render_id":"r:7",…},"images":[{"render_id":"r:7","variant":"highlight",…,"path":"/work/.pcs_runs/s-20261123-2018-c9de/renders/r0007_highlight.png"}]},{"index":2,"tool":"relation.query","status":"ok","result":{"holds":true,"margin_m":2.117,"predicate":"left_of","a":"ps:1/c:48","b":{"ego":[1.141,1.273,1.581]},"frame":{"ego":{"position":[1.141,1.273,1.209],"yaw_deg":105.4}},"definition":"centroid","axis_world":[-0.964,-0.265,0.0]}}],"full":"/work/.pcs_runs/s-20261123-2018-c9de/obs/o_0003.json"}
```

`r:7` highlights a whole couch (with a bag on one end), 1.8 m long; its centre lies 2.1 m to the observer's left.
The agent will not come back to this session, so it answers with `cleanup`:

```bash
pcs act s-20261123-2018-c9de <<'EOF'
{"tool": "answer.final", "args": {"answer": "yes", "grounding": [{"handle": "ps:1/c:48", "role": "target"}], "confidence": 0.8, "limitations": "The candidate also covers a bag lying on the couch.", "cleanup": true}}
EOF
```
```json
{"obs":"o:4","tool":"answer.final","status":"ok","scene_rev":0,"state_changed":true,"result":{"grounding":[{"handle":"ps:1/c:48","role":"target","saved_as":"sel:1"}],"confidence":0.8,"cleanup":true,"cleanup_result":{"freed_bytes":10145927,"files_deleted":11,"scene_copy":"deleted"}},"created":["sel:1"],"run_status":"FINISHED","full":"/work/.pcs_runs/s-20261123-2018-c9de/obs/o_0004.json"}
```

The renders, the overview and the scan copy are gone; the log remains, so `pcs show` still describes the session:

```bash
pcs show s-20261123-2018-c9de
```
```json
{"session":"s-20261123-2018-c9de","scene":"scannet:scene0025_00","status":"finished","last_obs":"o:4","scene_rev":0,"task":"…","observer":{"position":[1.141,1.273,1.209],"yaw_deg":105.4},"selections":[{"handle":"sel:1","name":"answer_target_1","n_points":8648,"box":{"min":[-1.546,0.597,0.0],"max":[-0.583,2.407,0.734]}}],"candidate_sets":[{"handle":"ps:1","n_candidates":422,"scale":"coarse"}],"view":{…},"overview":{"obs":"o:0","file":"deleted"},"renders":[{"render_id":"r:1","file":"deleted"},…,{"render_id":"r:7","file":"deleted"}],"memos":[{"obs":"o:1","text":"look to the observer's left"},{"obs":"o:2","text":"dark couch at the bottom of r:5"}],"scan_copy":"deleted"}
```

## Recovering from STALE_RENDER after an edit

The user asks: "Remove the red box, then tell me how far apart the other two boxes are." (synthetic sample `boxes3`)

```bash
pcs start --dataset synthetic --scene boxes3
```
```json
{"obs":"o:0","session":"s-20261123-2020-209b","status":"ok","scene_rev":0,"scene":{"id":"synthetic:boxes3","n_points":7500,…},…,"full":"/work/.pcs_runs/s-20261123-2020-209b/obs/o_0000.json"}
```

```bash
pcs act s-20261123-2020-209b <<'EOF'
{"tool": "view.preset", "args": {"preset": "top"}}
{"tool": "candidate.propose", "args": {"scale": "components"}}
EOF
```
```json
{"obs":"o:1","status":"ok","scene_rev":0,"batch":[{"index":1,"tool":"view.preset","status":"ok","result":{"render_id":"r:5",…},"images":[…]},{"index":2,"tool":"candidate.propose","status":"ok","result":{"proposal_set":"ps:1","scale":"components","n_candidates":74,…,"render_id":"r:6","n_marked":3,…},"created":["ps:1"],"images":[{"render_id":"r:6","variant":"marked",…,"marks":{"1":"ps:1/c:1","2":"ps:1/c:2","3":"ps:1/c:3"},"path":"/work/.pcs_runs/s-20261123-2020-209b/renders/r0006_marked.png"}]}],"view":{"active":"ps:1"},"full":"/work/.pcs_runs/s-20261123-2020-209b/obs/o_0001.json"}
```

In `r:6` mark 2 is the red box (marks 1 and 3 are the blue and the green box). Save it, then delete it from the
scene:

```bash
pcs act s-20261123-2020-209b <<'EOF'
{"tool": "select.save", "args": {"source": "ps:1/c:2", "name": "red box", "label": "box"}}
{"tool": "edit.delete", "args": {"handle": "obj:1"}}
EOF
```
```json
{"obs":"o:2","status":"ok","scene_rev":1,"state_changed":true,"warnings":[{"code":"PARTIAL_VISIBILITY","message":"obj:1: 929 of 1512 active points are not visible in r:6 (occluded or out of view)"}],"batch":[{"index":1,"tool":"select.save","status":"ok","result":{"saved":"obj:1","source":"ps:1/c:2","name":"red box",…},"created":["obj:1"]},{"index":2,"tool":"edit.delete","status":"ok","result":{"deleted":"obj:1","n_deleted":1512,"scene_rev":1,"affected_selections":["obj:1"]}}],"full":"/work/.pcs_runs/s-20261123-2020-209b/obs/o_0002.json"}
```

`scene_rev` is now 1. Selecting the other two boxes by their marks on `r:6` fails, because `r:6` shows the scene
before the edit:

```bash
pcs act s-20261123-2020-209b <<'EOF'
{"tool": "select.from_candidates", "args": {"render_id": "r:6", "marks": [1, 3]}}
EOF
```
```json
{"obs":"o:3","tool":"select.from_candidates","status":"error","scene_rev":1,"error":{"code":"STALE_RENDER","message":"r:6 shows scene_rev 0; current is 1","suggested_tools":["view.preset","view.set"]},"full":"/work/.pcs_runs/s-20261123-2020-209b/obs/o_0003.json"}
```

The exit code is 2 (an action failed on the scene), and the failed action changed nothing. Resending it would fail
again, and the candidate set `ps:1` is stale too, so propose again: that renders the current camera with new marks.

```bash
pcs act s-20261123-2020-209b <<'EOF'
{"tool": "candidate.propose", "args": {"scale": "components"}, "memo": "r:6 and ps:1 predate the delete; propose again on the edited scene"}
EOF
```
```json
{"obs":"o:4","tool":"candidate.propose","status":"ok","scene_rev":1,"result":{"proposal_set":"ps:2","scale":"components","n_candidates":73,…,"render_id":"r:7","n_marked":2,…},"created":["ps:2"],"images":[{"render_id":"r:7","variant":"marked",…,"marks":{"1":"ps:2/c:1","2":"ps:2/c:2"},"path":"/work/.pcs_runs/s-20261123-2020-209b/renders/r0007_marked.png"}],"view":{"active":"ps:2"},"full":"/work/.pcs_runs/s-20261123-2020-209b/obs/o_0004.json"}
```

`r:7` shows the blue box (mark 1) and the green box (mark 2); where the red box stood, the floor is empty except for
a few red points that were not part of its candidate.

```bash
pcs act s-20261123-2020-209b <<'EOF'
{"tool": "measure.distance", "args": {"a": "ps:2/c:1", "b": "ps:2/c:2", "definition": "box_gap"}}
EOF
```
```json
{"obs":"o:5","tool":"measure.distance","status":"ok","scene_rev":1,"result":{"distance_m":0.541,"definition":"box_gap","a":"ps:2/c:1","b":"ps:2/c:2","n_active_a":1527,"n_active_b":1504,"gap_xyz_m":[0.373,0.392,0.0],"box_a":{…},"box_b":{…}},"full":"/work/.pcs_runs/s-20261123-2020-209b/obs/o_0005.json"}
```

```bash
pcs act s-20261123-2020-209b <<'EOF'
{"tool": "answer.final", "args": {"answer": "Removed the red box. The other two boxes are 0.54 m apart at their closest (bounding-box gap).", "grounding": [{"handle": "ps:2/c:1", "role": "target"}, {"handle": "ps:2/c:2", "role": "target"}], "confidence": 0.9, "limitations": "A few stray points of the red box stay visible in r:7."}}
EOF
```
```json
{"obs":"o:6","tool":"answer.final","status":"ok","scene_rev":1,"state_changed":true,"result":{"grounding":[{"handle":"ps:2/c:1","role":"target","saved_as":"sel:1"},{"handle":"ps:2/c:2","role":"target","saved_as":"sel:2"}],"confidence":0.9},"created":["sel:1","sel:2"],"run_status":"FINISHED","full":"/work/.pcs_runs/s-20261123-2020-209b/obs/o_0006.json"}
```
