# Working in this repository

MiRAGE is an **evaluation library** for report generation. It ships what you
need to *run* an evaluation — references, annotations, configs — and you bring
the predictions you want scored. Keep that framing when deciding what belongs
in the repo.

Start here, then:

| document | covers |
|---|---|
| `README.md` | what MiRAGE measures, installation, full CLI surface |
| `SKILL.md` | running an evaluation; decomposition caches; serving-side failure modes |
| `configs/README.md` | every config key and the official settings per dataset |
| `data/*/README.md` | what each dataset provides and how to run it |

This file is the part that is not in those: how to work on the code without
breaking it quietly.

## Layout

```
infof1.py            generic text driver; reference is {instance: {article, claims}}
infof1_multivent.py  MultiVENT-Raw / MicroVent   (video, cited)
infof1_ragtime.py    RAGTIME                     (nugget Q/A groups)
infof1_magmar.py     MAGMaR                      (video, persona-scoped)
infof1_wikivideo.py  WikiVideo
citef1.py            generic citation driver; citef1_<dataset>.py mirrors each above
multivent.py         MultiVENT reference/queries loaders (NOT a driver)
mirage/              the package: metrics, scoring, decomposition, models, data_loader
scripts/             data preparation and cache building
```

`multivent.py` is the loader module; `infof1_multivent.py` is the driver. The
`microvent` **dataset** keeps its own name — it is a real 32-query dataset, not
a misspelling.

## Environment

The login-node Python cannot import `huggingface_hub`, and several drivers
import `datasets` at module load, so `python infof1_ragtime.py --help` fails
there. Use the venv:

```bash
PY=/exp/scale26/evals/microvent-eval/.venv/bin/python
```

`ffmpeg` is not on `PATH` on compute nodes. Video preparation needs:

```bash
export PATH=/cluster/apps/ffmpeg/7.1.2/bin:$PATH
export LD_LIBRARY_PATH=/cluster/apps/ffmpeg/7.1.2/lib:/cluster/apps/ffmpeg/7.1.2/lib64:$LD_LIBRARY_PATH
```

## Tests

```bash
python -m pytest tests/ -q \
  --ignore=tests/test_citef1_multivent_driver.py \
  --ignore=tests/test_citef1_ragtime.py \
  --ignore=tests/test_ragtime_info_driver.py
```

The three ignored modules fail to *collect* on the login node for the
`huggingface_hub` reason above. The remaining suite has **14 pre-existing
failures** in `test_video_source_drivers.py`. Establish that baseline before
and after a change rather than assuming a failure is yours — `git stash` and
re-run is the quickest way.

## Silent-failure modes specific to this code

Every one of these produces a plausible-looking number instead of an error.

- **`claims: []` in a prediction means "pre-decomposed, zero claims"**, not
  "please decompose". The driver iterates `claims_per_sentence` directly, so an
  empty list yields no predicted claims and **precision is 0.0000 for every
  instance** while recall still works (it scores reference claims against the
  prediction *text*). Seed one claim per sentence, `[[s] for s in sentences]`.
- **`--decompose_claims` defaults to `False`.** Pass it explicitly.
- **`--decomposition_cache` is a read-only frozen artifact.** It is built by
  `scripts/build_decomposition_cache.py`; the driver raises if the file does
  not exist and never creates one.
- **A reference that resolves nothing scores as zero recall, not an error.**
  References are keyed by `topic_id`, `query_id` or `persona_id` depending on
  granularity. `multivent.resolve_reference_key` tries all three — use it
  rather than hand-rolling a two-way lookup.
- **vLLM's OpenAI server ignores a per-request `fps` field.** Verified: the
  same video at fps 0.25/0.5/1.0/2.0 returns identical prompt token counts. A
  config that sets `fps` for an API judge is inert; do not describe such a run
  as having sampled at that rate. The real knob is `--media-io-kwargs
  '{"video": {"num_frames": N}}'` at server launch.
- **Do not pre-decimate frames in the video cache to "match" a sampling rate.**
  The server samples adaptively against a token budget, using a near-native rate
  for short clips. Re-encoding at a fixed fps cost -84.6% of prompt tokens on a
  3.8s clip.
- **A metric that is identically zero across every condition is a bug until
  proven otherwise.** Check before reporting; the other metric looking sensible
  is not evidence the pipeline is sound, because the two halves fail
  independently.

## Throughput, when running a grid

Collection evaluation is bound by **server-side video decode**, not GPU
inference (measured: GPU ~0.4s of a 12.7s request, prefix cache ~91%, queue
~0). vLLM caches decoded media, so throughput peaks near **2 workers per
endpoint**: more thrashes that cache, fewer starves the GPUs. Scale the worker
pool with the endpoint count, and shed workers when endpoints disappear.

Measure progress by **request volume, not units completed** — small units
finish first, so a completion rate always decays early and will mislead you
into "fixing" a slowdown that is not happening.

## Data conventions

Each `data/<dataset>/` ships annotations/references, a `README.md`, and a small
example prediction. It does **not** ship videos (point `--video_dir` at your own
copy). It does ship the MultiVENT-Raw, MAGMaR and WikiVideo system
predictions: their authors have given permission to distribute them. Any
*other* shared-task predictions are still not ours to release — say so and
point at the paper authors.

Prefer real files to symlinks: a symlink to `/exp/...` breaks for everyone who
clones, and an absolute symlink inside the repo breaks too. Relative symlinks
within `data/` are fine.
