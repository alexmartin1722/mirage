"""Generic InfoF1 driver.

Source-agnostic: works with any predicted text + claims and reference text +
claims.  No video/audio/document assumptions — just text-based reference
evaluation using an LLM scorer.

Prediction format (JSON, keyed by instance ID):
{
  "<id>": {
    "prediction": "generated text ...",
    "claims": [["claim 1a", "claim 1b"], ["claim 2a"]]
  }
}

Reference format (JSON, keyed by instance ID):
{
  "<id>": {
    "article": "reference text ...",
    "claims": ["ref claim 1", "ref claim 2"]
  }
}
"""

import os
import json
import argparse
import logging

from mirage.metrics.infof1 import f1_score
from mirage.prompts import CLAIM_VERIFICATION_TEXT_USER_PROMPT
from mirage.dedup import deduplicate_claims_exact, deduplicate_claims_semantic, create_text_scorer
from mirage.driver_common import (
    resolve_model_config, add_common_args, parse_args_with_config,
    extract_scores_and_verdicts, write_outputs, build_dedup_report_entry,
)

import datasets
import evaluate

logger = logging.getLogger(__name__)


class InfoF1(evaluate.Metric):
    def _info(self):
        return evaluate.MetricInfo(
            description="Info F1 Metric",
            citation="",
            inputs_description="Info F1 Metrics",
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
        predicted_claims=None,
        reference_claims=None,
        eval_type="reference",
        text_scorer="Qwen/Qwen2.5-7B-Instruct",
        prompt=CLAIM_VERIFICATION_TEXT_USER_PROMPT,
        api_config=None,
        unli_config=None,
        return_all_judgments=False,
    ):
        return f1_score(
            predicted_claims=predicted_claims,
            predicted_contexts=predictions,
            reference_claims=reference_claims,
            reference_contexts=references,
            eval_type=eval_type,
            text_scorer=text_scorer,
            video_scorer=text_scorer,
            user_prompt=prompt,
            api_config=api_config,
            unli_config=unli_config,
            return_all_judgments=return_all_judgments,
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="InfoF1 — generic, source-agnostic evaluation. "
                    "Works with any text-based predictions and references.",
    )
    add_common_args(parser, model_name_default="qwen_7b")
    parser.add_argument('--prediction', type=str, required=True,
                        help='Path to the prediction JSON')
    parser.add_argument('--reference', type=str, required=True,
                        help='Path to the reference JSON')
    parser.add_argument('--output_dir', type=str, default='outputs')
    return parse_args_with_config(parser)


def main():
    logging.basicConfig(level=logging.INFO)
    args = parse_args()

    with open(args.prediction) as f:
        prediction_json = json.load(f)
    with open(args.reference) as f:
        reference_json = json.load(f)

    text_verifier, _, api_config, unli_config = resolve_model_config(args)

    dedup_scorer = None
    if args.deduplicate_claims == 'semantic':
        dedup_scorer = create_text_scorer(text_verifier, api_config=api_config, unli_config=unli_config)

    infof1 = InfoF1()

    predictions_inputs = {
        "predictions": [],
        "references": [],
        "predicted_claims": [],
        "reference_claims": [],
        "topics": [],
    }
    dedup_report = {}

    for instance in prediction_json:
        if instance not in reference_json:
            logger.warning("Instance '%s' not in reference, skipping", instance)
            continue

        predictions_inputs['topics'].append(instance)
        ref = reference_json[instance]

        prediction = prediction_json[instance]['prediction']
        predicted_claims = []
        for sent_claims in prediction_json[instance]['claims']:
            for claim in sent_claims:
                if isinstance(claim, dict):
                    claim = claim.get('claim', '')
                predicted_claims.append(claim)
        original_claims = list(predicted_claims)

        if args.deduplicate_claims == 'exact':
            predicted_claims = deduplicate_claims_exact(predicted_claims)
        elif args.deduplicate_claims == 'semantic':
            if dedup_scorer is None:
                logger.warning("Semantic dedup requested for '%s' but scorer is None, skipping", instance)
            else:
                predicted_claims = deduplicate_claims_semantic(predicted_claims, dedup_scorer)

        if args.deduplicate_claims != 'none':
            dedup_report[instance] = build_dedup_report_entry(
                args.deduplicate_claims, original_claims, predicted_claims,
            )

        reference_claims = ref.get('claims', [])
        if isinstance(reference_claims, dict):
            reference_claims = list(reference_claims.keys())

        predictions_inputs['predictions'].append(prediction)
        predictions_inputs['references'].append(ref['article'])
        predictions_inputs['predicted_claims'].append(predicted_claims)
        predictions_inputs['reference_claims'].append(reference_claims)

    scores = infof1.compute(
        predictions=predictions_inputs['predictions'],
        references=predictions_inputs['references'],
        predicted_claims=predictions_inputs['predicted_claims'],
        reference_claims=predictions_inputs['reference_claims'],
        eval_type="reference",
        text_scorer=text_verifier,
        api_config=api_config,
        unli_config=unli_config,
        return_all_judgments=args.dump_claim_verdicts,
    )

    output_scores, claim_verdicts = extract_scores_and_verdicts(
        scores, predictions_inputs['topics'], args.dump_claim_verdicts,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    write_outputs(
        args.output_dir, args.prediction, "reference", args.model_name,
        "info_f1_scores", output_scores, claim_verdicts, dedup_report,
        extra_flags={"deduplicate_claims": args.deduplicate_claims},
    )


if __name__ == "__main__":
    main()
