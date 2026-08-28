# WikiVideo binary visual judge prompts

Alternative prompt profiles for the WikiVideo visual judge boundaries, usable
with `--prompts configs/prompts/wikivideo`. Each role has a `.system.txt` and a
`.user.txt`.

Two generic prompt profiles are provided at each supervised metric boundary:

- `cite_visual_baseline.*` judges one canonical claim against one source that
  the originating prediction sentence actually cites.
  `cite_visual_strict.*` additionally names general
  entity/relation/qualifier checks that distinguish complete visual support
  from topical or partial evidence.
- `info_collection_visual_baseline.*` judges one canonical claim against one
  video in the checked reference collection.
  `info_collection_visual_strict.*` applies the same general checks. The
  runner judges collection videos independently and uses `ANY` aggregation;
  sources found only in the annotation pool are not silently added to the
  official collection.

The primary target is the human `video OR ocr` union: scene content and text
visibly rendered in sampled frames are both visual evidence. The visual-only
media policy excludes audio, hidden caption tracks, transcripts, filenames,
and container metadata. Direct audio-only, video-only, and OCR-only labels are
target-side sensitivity analyses over the same predictions, so they create no
additional judge calls.

The prompts contain no examples and no benchmark claims, entities, sources,
or answers. They state only reusable visual citation and video-collection
semantics. Each user template contains the Python format field `{claim}`
exactly once; the video is supplied separately by the runner.

Each user template contains the Python format field `{claim}` exactly once; the
video is supplied separately by the runner. Overrides are validated against the
sentinels the template requires, so a prompt that drops a field is rejected at
load time rather than silently degrading every verdict.

Record the prompt text and its digest alongside any result. A filename alone is
not sufficient provenance, since prompt edits change judgments.
