# RAGTIME evaluation

This directory contains the converted inputs used by the RAGTIME-specific
MiRAGE drivers. RAGTIME is a text-report task with grouped question-and-answer
nuggets and document citations. Use `infof1_ragtime.py` and
`citef1_ragtime.py`; the generic drivers do not implement RAGTIME's grouped
nugget denominator.

## Official settings

The two reproducible task configs are:

| Setting | Config | Precision evidence |
|---------|--------|--------------------|
| Reference | `configs/ragtime_reference.json` | Grouped Q+A nugget proxies |
| Collection | `configs/ragtime_collection.json` | Raw RAGTIME document text |

Run both metrics in either setting:

```bash
python infof1_ragtime.py --config configs/ragtime_reference.json
python citef1_ragtime.py --config configs/ragtime_reference.json

python infof1_ragtime.py --config configs/ragtime_collection.json
python citef1_ragtime.py --config configs/ragtime_collection.json
```

The configs use `preds_dir=data/ragtime/predictions`. Pass `--prediction` to
evaluate one converted run instead. `configs/ragtime_api.json` is retained as
a legacy alias for the reference config; new experiments should name the
reference or collection config explicitly.

Both official configs decompose predicted sentences into atomic subclaims,
keep repeated claim occurrences, and set both `precision_claim_context` and
`recall_claim_context` to `none`. "No claim context" means the judge receives
no auxiliary text about a claim's origin; it still receives the nugget proxy,
prediction, cited source, or collection document that constitutes verification
evidence.

## Reference unit and denominator

An official raw RAGTIME nugget has this form:

```json
{
  "What did the system demonstrate?": [
    "OR",
    {
      "Answer A": ["document-a"],
      "Answer B": ["document-b", "document-c"]
    }
  ]
}
```

The converter preserves it canonically as:

```json
{
  "claims": {
    "What did the system demonstrate?": {
      "operator": "OR",
      "answers": [
        {"answer": "Answer A", "sources": ["document-a"]},
        {"answer": "Answer B", "sources": ["document-b", "document-c"]}
      ]
    }
  }
}
```

The top-level question is one reference item. In the checked-in official 2025
judged subset, 34 odd-numbered topics contain 543 OR groups and 1,075 raw
answer-map entries. Three entries in topic 1011 have an empty answer string;
they are excluded from scoring proxies, leaving 1,072 evaluable Q+A variants.
Their document IDs are preserved as `unattributed_sources` and remain eligible
for the gold Info Collection document scope. The recall denominator is still
**543**, not the number of answer variants. A binary OR group is supported when
any accepted Q+A variant is supported. Answer variants are judged atomically
as `Question: ...\nAnswer: ...`, and their source lists remain separate. This
is essential for Cite Recall: an answer cannot receive attribution credit
through a document that attests only a different answer.

The helpers also understand AND groups. Following the official denominator
rule, each accepted answer in an AND question becomes a separate denominator
item. The official converted subset currently contains only OR groups.

## Metric evidence by setting

Recall remains reference-based in both settings. The setting changes the
evidence used for precision:

| Metric | Reference setting | Collection setting |
|--------|-------------------|--------------------|
| Info Precision | Is each predicted subclaim supported by the grouped Q+A nugget proxies? | Is it supported by any selected raw RAGTIME document chunk? |
| Info Recall | Does the prediction attest any accepted answer for each grouped nugget? | Same as Reference Info Recall |
| Cite Precision | Is each predicted subclaim supported by Q+A proxies associated with that occurrence's cited sources? | Is it supported by the raw text of that occurrence's cited documents? |
| Cite Recall | Does the prediction attest a Q+A variant in a sentence citing a source that attests that same variant? | Same as Reference Cite Recall |

For collection Info Precision, `collection_document_scope=gold` is the official
default. Its topic collection is the ordered union of documents that attest
the reference nugget answers. `collection_document_scope=retrieved` instead
uses the run-level `references` retained as `documents` by the converter. The
retrieved scope measures faithfulness to a system's retrieved context and is a
useful variant, but it is not the official gold-collection setting.

Collection Cite Precision always uses the documents actually cited by each
predicted claim occurrence. `collection_document_scope` is accepted by the
CiteF1 driver so the two drivers can share a config, but it does not change
CiteF1 evidence.

## Converting official data

The official judged 2025 subset uses the odd-numbered side of the paired topic
files. Convert one run with that selection explicitly:

```bash
python scripts/conversion/convert_ragtime.py \
    --nuggets_dir /path/to/0208.finalized.combined.wllm-judged-docs \
    --run /path/to/run.jsonl \
    --topics /path/to/topics.jsonl \
    --topic_selection odd \
    --output_dir data/ragtime
```

For a directory of runs:

```bash
python scripts/conversion/convert_ragtime_batch.py \
    --nuggets_dir /path/to/0208.finalized.combined.wllm-judged-docs \
    --runs_dir /path/to/ragtime-runs \
    --topic_selection odd \
    --output_dir data/ragtime
```

Add `--scores_dir /path/to/human-scores` to the batch command to convert only
runs with a matching `*.scores.tsv` file. Without it, every file in
`--runs_dir` is converted. The batch converter writes the shared
`ragtime_reference.json` and one `predictions/ragtime_pred_*.json` per run.

Do not convert a grouped nugget reference into question-only claims or flatten
answer variants into independent claims. The drivers reject legacy references
whose answer-specific structure cannot be reconstructed.

## Building the document lookup

Collection evaluation needs a compact JSON object mapping document IDs to raw
text. It must include the gold nugget-supporting documents needed by InfoF1
and the cited or retrieved documents needed by the evaluated runs. Build it by
streaming the full collection:

```bash
python scripts/conversion/build_ragtime_docs_lookup.py \
    --reference data/ragtime/ragtime_reference.json \
    --preds_dir data/ragtime/predictions \
    --corpus /path/to/mlirtrans-docs-even-date.jsonl \
    --existing_lookup data/ragtime/cited_docs.json \
    --output data/ragtime/cited_docs.json
```

`--prediction` is repeatable when building a lookup for selected runs, and
`--corpus` is repeatable when the collection spans multiple JSONL files. The
builder preserves an existing lookup, adds requested documents found in the
corpus, and refuses to write when gold documents remain unresolved. Use
`--allow_missing` only for a deliberately incomplete diagnostic lookup;
unresolved submitted citation or run-document IDs are reported as warnings.

The bundled lookup contains 5,829 documents and covers all 4,533 gold source
IDs in the official reference. Rebuild it when evaluating additional runs so
their cited/retrieved documents are available too. Two malformed citation IDs
in the bundled historical runs are not present in the corpus; the builder
reports them and Cite Precision records them as unavailable.

## Document length and multiple citations

The collection config divides every complete document into deterministic
6,000-character chunks with 500-character overlap. All document text remains
eligible as evidence; this avoids passing an entire long document to the judge
or silently keeping only its prefix.

`citation_evidence_mode=independent` is the official RAGTIME Cite Precision
default. For each predicted subclaim, cited documents and their chunks are
checked separately with binary OR and evaluation stops after the first
supporting chunk. This prevents unrelated citations from being pooled into one
oversized context.

`citation_evidence_mode=joint` remains available as an explicit alternative
for text collection Cite Precision. Cited chunks are placed in source-tagged,
clearly separated windows bounded by `max_combined_chars` (20,000 in the
official configs), with binary OR across windows. No document content is
silently discarded.

Cite Recall is independent of that option. For each accepted Q+A variant and
each source that attests that variant, every prediction-sentence occurrence
that cites the source is judged separately. Recall takes the binary maximum
over those occurrence/source cells, with deterministic early stopping after a
supporting occurrence. It never concatenates separate report sentences, so two
sentences that each contain only half of the required evidence cannot jointly
earn attribution credit. Verdict provenance retains the source and sentence
occurrence IDs.

## Missing sources

There are two distinct missing-source cases:

- A reference answer can have no attesting source. It remains in its nugget
  group and can contribute to Info Recall, but it cannot independently earn
  Cite Recall attribution. Thirteen of the 543 official groups have no sourced
  answer at all and therefore score zero for Cite Recall; they are not removed
  from the denominator.
- A source ID can be absent from the compact document lookup. The official
  config sets `missing_gold_document_policy=error`, so missing gold Info
  Collection evidence stops evaluation with an actionable message. It sets
  `missing_cited_document_policy=warn`, so a missing submitted citation is
  recorded as unavailable and scores unsupported rather than aborting the
  whole run. The deprecated `missing_document_policy` remains a fallback for
  older configs. Cite Recall still uses the reference answer-to-source mapping
  and the prediction's citation-to-sentence mapping; it does not use raw
  document text.

Reference evaluation does not load `docs_lookup`, because its precision
evidence is the grouped nugget proxy rather than raw document text.
