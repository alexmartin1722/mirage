# WikiVideo evaluation

This directory contains the WikiVideo inputs used by the WikiVideo-specific
MiRAGE drivers. WikiVideo is a video-report task: systems write an article for a
topic and cite the videos that support it. Use `infof1_wikivideo.py` and
`citef1_wikivideo.py`.

The videos themselves are **not** in this repository. Download them from
[huggingface](https://huggingface.co/datasets/hltcoe/wikivideo) and point
`--video_dir` at the directory holding them; only collection evaluation needs
them.

## Official settings

| Setting | Config | Precision evidence |
|---------|--------|--------------------|
| Reference | `configs/wikivideo_reference.json` | Reference claims for the topic |
| Collection | `configs/wikivideo_collection.json` | The topic's videos |

```bash
python infof1_wikivideo.py --config configs/wikivideo_reference.json \
    --prediction data/wikivideo/model_preds/qwen_72b_cag_relevant_citations.json

python citef1_wikivideo.py --config configs/wikivideo_collection.json \
    --prediction data/wikivideo/model_preds/qwen_72b_cag_relevant_citations.json \
    --video_dir /path/to/wikivideo/videos
```

`configs/wikivideo_*_clue.json` run the same evaluations with the CLUE judge.
`configs/wikivideo_api.json` is retained as a legacy alias for the reference
config; name the reference or collection config explicitly in new work.

## Files

| Path | Contents |
|------|----------|
| `human_eval_subset.json` | Reference for the 10 human-annotated topics |
| `model_preds/*.json` | Three system predictions (`qwen_72b_cag`, `qwen_72b_rag`, `qwen3_llm_only`) |
| `model_preds/metric_outputs/` | Previously computed metric outputs, kept for comparison |
| `human_judgments/` | The three human judgment types, below |

`human_eval_subset.json` is keyed by topic. Each entry holds `article` (the gold
report), `claims`, `claims_to_supporting_videos` (the reference claim to video
mapping that defines the recall denominator), `videos` (the topic's video IDs),
`original_article`, and `query_id`.

Predictions are keyed by the same topics, each with `prediction` (the generated
report), `sentences`, `claims` (per-sentence claim lists), and `citations`
(per-sentence cited video IDs). Because predictions already carry per-sentence
`claims`, the drivers treat them as pre-decomposed and do not call a
decomposition model for them.

## Human judgments

Three independent judgment types, each measuring something different. They are
not interchangeable, and a metric can agree with one while disagreeing with
another.

| Directory | Judgment | Shape |
|-----------|----------|-------|
| `human_judgments/human_preference/` | **EQJ** — extrinsic quality | Likert rating of each system's report per topic |
| `human_judgments/metric_preference/` | **ICJ** — intrinsic claim judgments | Per-claim support labels, from which human precision/recall/F1 are derived |
| `human_judgments/grounding_judgments/` | **GJ** — grounding | Per-claim modality labels |

- **EQJ** — `preference_json_{1,2,5}.json`, one file per annotator. Each file
  scores the three systems per topic by *position* (`first_prediction`,
  `second_prediction`, `third_prediction`), so `preference_key.json` is required
  to map position to system, and that mapping differs by topic. The file numbers
  are annotator IDs, not indices: `1`, `2`, `5`.
- **ICJ** — `metric_{prediction,reference}_<system>_annotator_{1,2,3}_DONE.json`,
  giving 3 systems x 3 annotators for predictions and for the reference. The
  prediction files supply the precision side and the reference files the recall
  side.
- **GJ** — one CSV per system with `Answer.video`, `Answer.ocr`,
  `Answer.audio`, `Answer.neither`, and a sanity check column. A claim counts as
  grounded when it is *not* `neither`, i.e. any modality attests it. Read the
  columns rather than assuming a visual-only definition: grounding computed as
  video-or-OCR gives materially different numbers from the audiovisual union.

`README_human_metric.md` and `README_human_preference.md` are the instructions
given to annotators, and are the authoritative statement of what each judgment
means.

When correlating metric scores with these judgments, report each annotator
alongside any average. Annotator spread is large here — extrinsic Cite precision
agreement ranged from 0.03 to 0.40 across the three EQJ annotators, so a single
annotator can reverse a conclusion.

## Visual-only collection evidence

WikiVideo's collection configs use a visual-only media policy: audio is stripped
before the judge sees a video, so a claim must be supported by scene content or
on-screen text. See the "Visual-only collection evidence" section of the top
level `README.md` for the stream and verification policy options.

Note that `video_verification_policy=strict_visual` requires a prompt-based
judge. CLUE scores a (claim, media) pair natively and cannot consume the strict
visual-evidence prompt, so the CLUE collection config uses `default`. That is a
forced difference between the two judges, not a tuning choice.
