# Scene engine v5 (opt-in)

`inference/scene_v5.py` is a second way to turn one camera frame into counts. It is used only when
`FRAME_METRICS_MODE=distance` **and** `SCENE_ENGINE=v5`. The default is `SCENE_ENGINE=legacy`
(`inference/scene.py`), so nothing changes unless you switch it on. The API response is identical.

## What it adds

| Problem on real photos | What v5 does |
|---|---|
| A seated person boxed twice (upper body + legs) | merges stacked / part-of-person boxes |
| Seated students with legs visible counted as standing | pose model: bent legs, ankles near the hips => seated |
| Seated people counted in the queue | chair, cup or bent legs removes them from queue candidacy |
| Standing people at a counter counted as seated | "no sign of seating anywhere" check |
| Big foreground person cut by the bottom edge dropped as a "hand" | kept if confidence >= 0.50 and height >= 30% of the photo |
| Small people at the back missed | enlarged tiles (only in views with tables) |

## Settings (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `SCENE_ENGINE` | `legacy` | `legacy` or `v5` |
| `V5_YOLO_WEIGHTS` | `yolo11x.pt` | person / chair / cup / table detector (looked up in `models/`, else downloaded) |
| `V5_POSE_WEIGHTS` | `yolo11m-pose.pt` | pose model for the legs rule |
| `V5_IMGSZ` | `1280` | detector input size |
| `V5_SCENE` | `auto` | `auto`, `dining` (tables: seated unless legs stand) or `mixed` (never assume) |
| `V5_DINING_SEATED_MIN` | `0.7` | `auto` treats the view as a dining hall only if this share already looks seated |

Everything else (queue distance, elongation, seat thresholds, zones) is a constant at the top of the file.
Queue and seated weights are the same `models/queue_classifier.pt` and `models/seated_classifier.pt`.

## Measured, honestly (6 hand-counted photos in `data/samples/benchmark_raw`, CPU, yolo11x)

Counts are headcount / queue / sitting. Ground truth is from `data/samples/README.md`
(rush hour lists 32 "standing" people, used here as the queue figure).

| photo | hand | legacy | v5 (defaults) |
|---|---|---|---|
| img_419_queue_and_seated | 39/25/13 | 44/28/16 | 38/22/16 |
| img_phone_perfect_match_27 | 27/19/8 | 26/18/8 | 26/17/9 |
| img_seated_hall_28 | 27/0/26 | 32/0/28 | 26/0/25 |
| img_rush_hour_queue_and_dining | 51/32/19 | 44/18/22 | 42/13/21 |
| img_counter_queue_alignment | 28/28/0 | 30/29/1 | 26/24/0 |
| img_small_queue_exact_match | 4/4/0 | 4/4/0 | 4/3/1 |

Total absolute miss over the 6 photos: headcount 20 (legacy) vs 14 (v5), sitting 9 vs 8,
**queue 19 vs 29**. So v5 is better on headcount and about equal on sitting, and **worse on queue counts**,
mainly the rush-hour photo. Six photos is a smoke test, not a benchmark.

With the old dining threshold (0.3) v5 counted only 4 queued on img_419 and 0 on the rush-hour photo,
because everybody in a view with tables was called seated. That is why the default is now 0.7.

## When to use it

* Photos or a camera view where seated people show their legs (bench rows), or where a cut-off person
  stands at a counter. These were v5's targets, and the team's benchmark has few such photos.
* Not yet proven on the mounted camera. Compare both engines on real frames from it before switching.

## Cost

Three neural nets plus extra passes. On a laptop-class CPU one photo took roughly 2 to 18 seconds
(legacy: 1.5 to 6). A small free server may be too slow or run out of memory with `yolo11x`; try
`V5_YOLO_WEIGHTS=yolo11m.pt` and re-check the counts.

## Privacy

Nothing in this module writes an image or a crop to disk. Weights live in `models/` and are git-ignored.
