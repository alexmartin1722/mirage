# RAGTIME binary judge prompts

Alternative prompt profiles for the RAGTIME judge boundaries, usable with
`--prompts configs/prompts/ragtime`. Each role has a `.system.txt` and a
`.user.txt`.

Two profiles are provided at each supervised metric boundary:

- `cite_source_baseline.*` judges a report statement against one exact cited
  document. `cite_source_strict.*` additionally names the general
  entity/relation/qualifier checks that often distinguish full support from
  topical or partial evidence. The statement can be an atomic subclaim or an
  undecomposed sentence.
- `cite_source_equivalence_aware.*` keeps the strict component checks while
  explicitly accepting meaning-preserving logical equivalence,
  translations/aliases, and locally unambiguous reference resolution.
- `info_nugget_baseline.*` judges an official RAGTIME Question-and-Answer proxy
  against report evidence. `info_nugget_strict.*` applies the same general
  entity/relation/qualifier checks. The accepted Answer is part of the
  hypothesis: question-only coverage is not MiRAGE RAGTIME Info Recall.
- `decomposition_conservative.user.txt` is a conservative claim-splitting
  prompt.

The prompts contain no examples and no benchmark claims, entities, or answers;
they express only reusable text-RAG/report/source semantics.

User templates use Python format fields: `{context}` plus `{claim}`. Each field
must appear exactly once — overrides are validated against the sentinels the
template requires, so a prompt that drops a field is rejected at load time
rather than silently degrading every verdict.

Record the prompt text and its digest alongside any result. A filename alone is
not sufficient provenance, since prompt edits change judgments.
