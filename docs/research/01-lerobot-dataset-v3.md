# Research note 01: LeRobot dataset v3 layout and intervention flag

Pinned to huggingface/lerobot main at commit `09227cf4ec76287a2a3858645b532418b799cdf1` (fetched 2026-12-14), latest release tag seen via `gh api` was `v0.7.1`. Source links below use that commit.

## Summary

- v3 packs many episodes per Parquet and MP4 file; episode boundaries live in `meta/episodes/*.parquet`, not in filenames.
- Size and chunk rules are code constants with per-dataset overrides in `info.json`.
- LeRobot has no "intervention phase" concept beyond one boolean per frame: `intervention` (rollout/DAgger recording). The older HIL-SERL path uses `is_intervention`, but only inside replay-buffer `complementary_info`, not as a recorded dataset column.
- Phases (recovery vs correction vs autonomous) are not stored as separate labels. We must derive or add our own.

## Findings

On-disk layout
- v3 design: tabular data in Parquet, video in MP4 sharded per camera, metadata as JSON/Parquet. Source: [lerobot-dataset-v3.mdx](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/docs/source/lerobot-dataset-v3.mdx)
- Top-level files: `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, `meta/episodes/` (chunked Parquet), `data/`, `videos/`, optional `scores/` (per-frame score Parquet, named files, `data/` untouched). Same doc as above.
- Path constants: `CHUNK_FILE_PATTERN = "chunk-{chunk_index:03d}/file-{file_index:03d}"`, data path `data/<pattern>.parquet`, video path `videos/{video_key}/<pattern>.mp4`, episodes path `meta/episodes/<pattern>.parquet`, tasks `meta/tasks.parquet`. Source: [datasets/utils.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/utils.py)
- Codebase version string is `"v3.0"`. Source: [datasets/utils.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/utils.py) (the grep hit was in this file or a sibling; real dataset confirms `"codebase_version": "v3.0"` in [svla_so101_pickplace info.json](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/raw/main/meta/info.json))
- `info.json` real example keys: `codebase_version`, `robot_type`, `total_episodes`, `total_frames`, `total_tasks`, `chunks_size`, `fps`, `splits`, `data_path`, `video_path`, `features`, `data_files_size_in_mb`, `video_files_size_in_mb`. Source: [svla_so101_pickplace info.json](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/raw/main/meta/info.json)
- Video features carry an `info` block (`video.codec` av1, `video.pix_fmt` yuv420p, `video.fps`, `has_audio`). Same example.
- `lerobot-dataset-v3.mdx` says `info.json` also holds `"storage_format": "lance"` only for the optional LanceDB backend. Default is Parquet+MP4.

Chunking and file size rules
- Defaults: `DEFAULT_CHUNK_SIZE = 1000` (max number of files per chunk, not episodes), `DEFAULT_DATA_FILE_SIZE_IN_MB = 100`, `DEFAULT_VIDEO_FILE_SIZE_IN_MB = 200`. Source: [datasets/utils.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/utils.py)
- Datasets override these: the so101 example has `video_files_size_in_mb: 500` and `data_files_size_in_mb: 100`. Source: [info.json](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/raw/main/meta/info.json)
- Writer rolls to a new data file when `latest_size + avg_size_per_frame * new_frames >= data_files_size_in_mb`; videos roll when `latest_size + new_episode_size >= video_files_size_in_mb`. Source: [dataset_writer.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/dataset_writer.py)
- Writer is incremental; `dataset.finalize()` is mandatory before push or parquet footers are missing and files are corrupt. Source: [lerobot-dataset-v3.mdx](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/docs/source/lerobot-dataset-v3.mdx)

Episode index and tasks
- Per-episode metadata fields seen in writer: `episode_index`, `dataset_from_index`, `dataset_to_index` (global frame range), `videos/{key}/chunk_index`, `videos/{key}/file_index`, `videos/{key}/from_timestamp`, `videos/{key}/to_timestamp`; reader also uses `data/chunk_index`, `data/file_index`, `meta/episodes/chunk_index`, `meta/episodes/file_index`. Sources: [dataset_writer.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/dataset_writer.py), [dataset_metadata.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/dataset_metadata.py)
- Tasks table: pandas frame indexed by task string with a `task_index` column; new tasks get sequential indices. Source: [dataset_metadata.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/dataset_metadata.py)

Feature naming and timestamps
- Auto-populated default features: `timestamp` float32, `frame_index`, `episode_index`, `index`, `task_index` all int64, shape `(1,)`. Callers must not supply them; a frame dict needs a `task` string. Sources: [constants.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/utils/constants.py), [feature_utils.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/feature_utils.py)
- Timestamp is synthetic: `timestamp = frame_index / fps`, episode-relative. Real capture time is not stored. Source: [dataset_writer.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/dataset_writer.py)
- Video timeline offset per episode is `from_timestamp`/`to_timestamp` in the shared MP4. Same file.
- Naming in the example: `action`, `observation.state`, `observation.images.<cam>`. RL constants: `next.reward`, `next.truncated`, `next.done`. Sources: [info.json](https://huggingface.co/datasets/lerobot/svla_so101_pickplace/raw/main/meta/info.json), [constants.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/utils/constants.py)
- Docs say `meta/stats.json` holds global mean/std/min/max per feature. I did not open its schema. Source: [lerobot-dataset-v3.mdx](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/docs/source/lerobot-dataset-v3.mdx)

v2.1 vs v3
- v2.1 (tag v0.3.3): `CODEBASE_VERSION = "v2.1"`, one Parquet per episode `data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet`, one MP4 per episode per camera `videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4`, chunk size 1000 episodes. Sources: [v0.3.3 lerobot_dataset.py](https://raw.githubusercontent.com/huggingface/lerobot/v0.3.3/src/lerobot/datasets/lerobot_dataset.py), [v0.3.3 utils.py](https://raw.githubusercontent.com/huggingface/lerobot/v0.3.3/src/lerobot/datasets/utils.py)
- v2.1 also used `meta/episodes.jsonl`, `meta/episodes_stats.jsonl`, `meta/tasks.jsonl` (kept as legacy constants in current code). Source: [datasets/utils.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/utils.py)
- v3 changes: many episodes per file, video path puts `{video_key}` first, metadata moves to Parquet, offsets replace filenames. Converter: `python -m lerobot.scripts.convert_dataset_v21_to_v30`. v3 ships in `lerobot >= 0.4.0`. Source: [lerobot-dataset-v3.mdx](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/docs/source/lerobot-dataset-v3.mdx)

Intervention flag, what the code does
- Current HIL path (`lerobot-rollout --strategy.type=dagger`): adds one extra feature `{"dtype": "bool", "shape": (1,), "names": None}` named `intervention`. Source: [rollout/configs.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rollout/configs.py)
- Frames are written with `"intervention": np.array([True], dtype=bool)` for human-controlled frames, `[False]` for policy frames (only recorded when `record_autonomous=true`). Source: [rollout/strategies/dagger.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rollout/strategies/dagger.py)
- Docs: HIL dataset has an extra `intervention` column marking human frames; it must be removed with `lerobot-edit-dataset ... remove_feature` before merging with plain demos because merges need identical features. Source: [hil_data_collection.mdx](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/docs/source/hil_data_collection.mdx)
- Recovery vs correction is a protocol (RaC) the strategy follows, but both are tagged the same `intervention=True`; no separate phase column was found. Same doc.
- HIL-SERL path: `TeleopEvents.IS_INTERVENTION = "is_intervention"`. Actor puts it into `complementary_info` of each transition next to `discrete_penalty`; learner copies intervention transitions into the offline buffer. Sources: [teleoperators/utils.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/teleoperators/utils.py), [rl/actor.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rl/actor.py), [rl/learner.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rl/learner.py)
- HIL-SERL dataset recording (`gym_manipulator.py`) declares only `action`, `next.reward`, `next.done`, optional `complementary_info.discrete_penalty`, plus obs. `is_intervention` is not a recorded column there. Source: [rl/gym_manipulator.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rl/gym_manipulator.py)
- `next.done` is the episode-termination flag (`DONE`), not an intervention marker. Source: [constants.py](https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/utils/constants.py)
- `complementary_info.<name>` is a naming prefix convention for extra per-step data, seen only for `discrete_penalty` in the recorder. Source: gym_manipulator.py above.

## Recommendation

Export v3.0 with defaults (100 MB data, 200 MB video, chunk size 1000), one bool `intervention` feature (shape `(1,)`, names `None`) matching the DAgger strategy, and keep richer phase labels (autonomous / recovery / correction) in our own side table or extra int feature, so stock LeRobot tools still read the dataset.

## Still unknown

- Exact schema of `meta/stats.json` and `meta/episodes` stats columns (not opened).
- Whether `lerobot.datasets` writes `info.json` `splits` and per-feature `fps` identically across versions (only seen in one HF example).
- Primary papers not fetched: HIL-SERL, RaC (arXiv 2509.07953 is cited by the docs), LeRobot paper. The convention claims above come from code and docs only.
- Hand-check: which file defines `CODEBASE_VERSION = "v3.0"` (grep was across three files at once; a real v3 `info.json` confirms the value).
- Release tag for first v3 support: docs say `>= 0.4.0`, I did not check the tag's contents.
- Whether older HF datasets use `next.done` plus `complementary_info.is_intervention` (no such dataset checked).

## Links

- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/docs/source/lerobot-dataset-v3.mdx
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/docs/source/hil_data_collection.mdx
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/utils.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/dataset_writer.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/dataset_metadata.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/datasets/feature_utils.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/utils/constants.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rollout/configs.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rollout/strategies/dagger.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rl/actor.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rl/learner.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/rl/gym_manipulator.py
- https://github.com/huggingface/lerobot/blob/09227cf4ec76287a2a3858645b532418b799cdf1/src/lerobot/teleoperators/utils.py
- https://raw.githubusercontent.com/huggingface/lerobot/v0.3.3/src/lerobot/datasets/lerobot_dataset.py
- https://raw.githubusercontent.com/huggingface/lerobot/v0.3.3/src/lerobot/datasets/utils.py
- https://huggingface.co/datasets/lerobot/svla_so101_pickplace/raw/main/meta/info.json
