"""Generic CiteF1 driver.

Source-agnostic: works with any predicted text + claims + citations and
reference text + claims.  No video/audio/document assumptions — just
text-based reference evaluation using an LLM scorer.

Prediction format (JSON, keyed by instance ID):
{
  "<id>": {
    "prediction": "generated text ...",
    "sentences": ["sent 1", "sent 2"],
    "claims": [["claim 1a", "claim 1b"], ["claim 2a"]],
    "citations": [["source_id_1"], ["source_id_2"]]
  }
}

Reference format (JSON, keyed by instance ID):
{
  "<id>": {
    "article": "reference text ...",
    "claims": {
      "ref claim 1": {"sources": ["source_id_1"]},
      "ref claim 2": {"sources": ["source_id_2", "source_id_3"]}
    }
  }
}
"""

import os
import json
import argparse
import logging

import datasets
import evaluate

from mirage.metrics.citef1 import f1_score
from mirage.dedup import create_text_scorer
from mirage.driver_common import (
    resolve_model_config, add_common_args, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_claim_occurrences,
    resolve_claim_context_modes, claim_context_output_flags,
    verdict_output_flags,
    transform_claims_per_sentence, decontextualize_claim_source_mapping,
)

logger = logging.getLogger(__name__)


class CiteF1(evaluate.Metric):
    def _info(self):
        return evaluate.MetricInfo(
            description="Cite F1 Metric",
            citation="",
            inputs_description="Cite F1 Metrics",
            features=[
                datasets.Features(
                    {
                        "predictions": datasets.Value("string", id="sequence"),
                        "references": datasets.Value("string", id="sequence"),
                    }
                )
            ],
            codebase_urls=[""],
            reference_urls=["", ""],
        )

    def _compute(
        self,
        predictions,
        references,
        pred_claims_to_videos,
        pred_videos_to_sentences,
        ref_claims_to_videos,
        ref_videos_to_claims,
        eval_type='reference',
        text_scorer="Qwen/Qwen2.5-7B-Instruct",
        api_config=None,
        unli_config=None,
        return_all_judgments=False,
        citation_evidence_mode="independent",
        precision_claim_context="none",
        recall_claim_context="none",
    ):
        return f1_score(
            predicted_contexts=predictions,
            predicted_claims=pred_claims_to_videos,
            predicted_videos_to_sentences=pred_videos_to_sentences,
            reference_contexts=references,
            reference_claims=ref_claims_to_videos,
            reference_videos_to_claims=ref_videos_to_claims,
            eval_type=eval_type,
            text_scorer=text_scorer,
            video_scorer=text_scorer,
            api_config=api_config,
            unli_config=unli_config,
            return_all_judgments=return_all_judgments,
            citation_evidence_mode=citation_evidence_mode,
            precision_claim_context=precision_claim_context,
            recall_claim_context=recall_claim_context,
        )


def _load_ref_claims(ref_instance):
    """Extract claim->sources and source->claims mappings from a reference entry.

    Accepts two reference claim formats:
      1. Dict: {"claim": {"sources": [...]}} or {"claim": {"supporting_videos": [...]}}
      2. List: ["claim1", "claim2"] (no source mapping — citation recall is skipped)
    """
    raw = ref_instance.get('claims', ref_instance.get('claims_to_supporting_videos', {}))
    claims_to_sources = {}
    sources_to_claims = {}

    if isinstance(raw, list):
        for claim in raw:
            claims_to_sources[claim] = []
        return claims_to_sources, sources_to_claims

    for claim, meta in raw.items():
        if isinstance(meta, dict):
            sources = meta.get('sources', meta.get('supporting_videos', []))
        elif isinstance(meta, list):
            sources = meta
        else:
            sources = []
        if not sources:
            continue
        claims_to_sources[claim] = sources
        for src in sources:
            if src not in sources_to_claims:
                sources_to_claims[src] = []
            if claim not in sources_to_claims[src]:
                sources_to_claims[src].append(claim)

    return claims_to_sources, sources_to_claims


def parse_args():
    parser = argparse.ArgumentParser(
        description="CiteF1 — generic, source-agnostic evaluation. "
                    "Works with any text-based predictions and references.",
    )
    add_common_args(parser, model_name_default="qwen_7b")
    parser.add_argument('--prediction', type=str, required=True,
                        help='Path to the prediction JSON')
    parser.add_argument('--reference', type=str, required=True,
                        help='Path to the reference JSON')
    parser.add_argument('--output_dir', type=str, default='outputs')
    args = parse_args_with_config(parser)
    if args.eval_type == "collection" and args.citation_evidence_mode == "joint":
        parser.error("--citation_evidence_mode joint is not supported for collection evaluation")
    os.makedirs(args.output_dir, exist_ok=True)
    return args


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    with open(args.prediction) as f:
        prediction_data = json.load(f)
    with open(args.reference) as f:
        reference_data = json.load(f)

    text_verifier, _, api_config, unli_config = resolve_model_config(args)
    precision_mode, recall_mode = resolve_claim_context_modes(args)

    dedup_scorer = None
    if args.deduplicate_claims == 'semantic':
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    ref_claims_to_sources = {}
    ref_sources_to_claims = {}
    for instance in reference_data:
        c2s, s2c = _load_ref_claims(reference_data[instance])
        if recall_mode == "decontextualize":
            c2s = decontextualize_claim_source_mapping(
                args, c2s, reference_data[instance]['article'],
            )
        ref_claims_to_sources[instance] = c2s
        ref_sources_to_claims[instance] = s2c

    pred_sources_to_sentences = {}
    pred_claims_to_sources = {}
    dedup_report = {}

    for instance in prediction_data:
        if instance not in reference_data:
            logger.warning("Instance '%s' not in reference, skipping", instance)
            continue

        pred_sources_to_sentences[instance] = {}
        pred_claims_to_sources[instance] = []

        claims = prediction_data[instance]['claims']
        citations = prediction_data[instance]['citations']
        sentences = prediction_data[instance]['sentences']
        if args.decompose_claims or precision_mode == "decontextualize":
            claims = transform_claims_per_sentence(
                args,
                sentences,
                claims,
                prediction_data[instance]['prediction'],
                decontextualize=precision_mode == "decontextualize",
            )

        normalized_citations = []
        for i, sentence in enumerate(sentences):
            sentence_citations = []
            for citation in citations[i]:
                if citation not in sentence_citations:
                    sentence_citations.append(citation)
            normalized_citations.append(sentence_citations)
            for citation in sentence_citations:
                if citation not in pred_sources_to_sentences[instance]:
                    pred_sources_to_sentences[instance][citation] = []
                pred_sources_to_sentences[instance][citation].append({
                    "occurrence_id": f"{instance}:s{i}",
                    "sentence_index": i,
                    "sentence": sentence,
                })

        occurrences, report = build_claim_occurrences(
            instance,
            claims,
            normalized_citations,
            deduplicate_claims=args.deduplicate_claims,
            dedup_scorer=dedup_scorer,
            sentences=sentences,
        )
        pred_claims_to_sources[instance] = occurrences
        if report is not None:
            dedup_report[instance] = report

    predictions_inputs = {
        "predictions": [],
        "references": [],
        "pred_claims_to_videos": [],
        "pred_videos_to_sentences": [],
        "ref_claims_to_videos": [],
        "ref_videos_to_claims": [],
        "topics": [],
    }
    for instance in prediction_data:
        if instance not in reference_data:
            continue
        predictions_inputs['predictions'].append(prediction_data[instance]['prediction'])
        predictions_inputs['references'].append(reference_data[instance]['article'])
        predictions_inputs['pred_claims_to_videos'].append(pred_claims_to_sources[instance])
        predictions_inputs['pred_videos_to_sentences'].append(pred_sources_to_sentences[instance])
        predictions_inputs['ref_claims_to_videos'].append(ref_claims_to_sources[instance])
        predictions_inputs['ref_videos_to_claims'].append(ref_sources_to_claims[instance])
        predictions_inputs['topics'].append(instance)

    citef1 = CiteF1()
    scores = citef1.compute(
        predictions=predictions_inputs['predictions'],
        references=predictions_inputs['references'],
        pred_claims_to_videos=predictions_inputs['pred_claims_to_videos'],
        pred_videos_to_sentences=predictions_inputs['pred_videos_to_sentences'],
        ref_claims_to_videos=predictions_inputs['ref_claims_to_videos'],
        ref_videos_to_claims=predictions_inputs['ref_videos_to_claims'],
        eval_type="reference",
        text_scorer=text_verifier,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=args.dump_claim_verdicts,
        citation_evidence_mode=args.citation_evidence_mode,
        precision_claim_context=precision_mode,
        recall_claim_context=recall_mode,
    )

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs['topics'], args.dump_claim_verdicts,
    )
    write_outputs(
        args.output_dir, args.prediction, "reference", args.model_name,
        "cite_f1_scores", output_scores, claim_verdicts, dedup_report,
        extra_flags={
            "deduplicate_claims": args.deduplicate_claims,
            "citation_evidence_mode": args.citation_evidence_mode,
            **claim_context_output_flags(args),
            **verdict_output_flags(args),
        },
    )


if __name__ == "__main__":
    main()
