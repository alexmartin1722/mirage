"""Per-topic ROUGE and BERTScore for generated reports.

Matches the reference implementation used for the WikiVideo and MAGMaR runs:
one ROUGE-1/2/L and one BERTScore F1 per topic, comparing a prediction's text
against the topic's reference text, written to `<output_dir>/rouge/<pred>.json`
and `<output_dir>/bertscore/<pred>.json`.

RAGTIME has no prose reference article: its reference is a set of grouped
question-and-answer nuggets, and its `article` field is those nuggets serialized
as "Question: ... Accepted answers (OR): - ...". `--ragtime_qa_mode` selects how
that becomes reference text:

  rendered  the serialized form verbatim, i.e. the `article` field as shipped
  content   only the question and accepted-answer text, dropping the
            "Question:" / "Accepted answers (OR):" / "-" scaffolding

The scaffolding is identical for every topic and never appears in a generated
report, so under `rendered` it contributes reference tokens that no prediction
can match. That depresses ROUGE recall by a roughly constant amount rather than
changing which system ranks above which, but it makes the absolute numbers hard
to compare with prose-reference datasets. `content` is the fairer view of
n-gram overlap against the nuggets themselves; both are reported so the choice
is visible.
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import evaluate


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model_preds', required=True, help='Prediction JSON keyed by topic')
    p.add_argument('--ref', '--human_eval', dest='human_eval', required=True,
                   help='Reference JSON keyed by topic (or by title, with --queries)')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--queries', default=None,
                   help='Queries JSONL mapping numeric query_id to title, when the '
                        'reference is keyed by title but predictions by query_id')
    p.add_argument('--ragtime_qa_mode', choices=['rendered', 'content'], default=None,
                   help='Build RAGTIME reference text from the QA nuggets. Omit for '
                        'datasets whose reference has a prose article.')
    p.add_argument('--batch_size', type=int, default=16,
                   help='BERTScore batch size')
    p.add_argument('--seed', type=int, default=42)
    return p.parse_args()


def load_query_id_map(path):
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                e = json.loads(line)
                out[e['query_id']] = e['title']
    return out


def qa_content_text(entry):
    """Question and accepted-answer text only, without the serialization scaffolding."""
    parts = []
    for question, group in entry['claims'].items():
        parts.append(question)
        for answer in group['answers']:
            parts.append(answer['answer'])
    return ' '.join(parts)


def reference_text(entry, ragtime_qa_mode):
    if ragtime_qa_mode == 'content':
        return qa_content_text(entry)
    # 'rendered' and the prose-article datasets both use the article field: for
    # RAGTIME that field already *is* the serialized QA nuggets.
    return entry['article']


def main():
    args = parse_args()
    set_seed(args.seed)

    # `evaluate` caches intermediate state per (metric, experiment_id). Parallel
    # processes sharing the default experiment_id delete each other's arrow files
    # and fail with FileNotFoundError, so give each run its own id.
    experiment_id = f'{os.path.basename(args.model_preds)}-{args.ragtime_qa_mode}-{os.getpid()}'
    rouge = evaluate.load('rouge', experiment_id=experiment_id)
    bertscore = evaluate.load('bertscore', experiment_id=experiment_id)

    human_eval = json.load(open(args.human_eval))
    predictions = json.load(open(args.model_preds))
    id_map = load_query_id_map(args.queries) if args.queries else None

    topics, preds, refs = [], [], []
    for topic in predictions:
        ref_key = id_map[topic] if id_map else topic
        if ref_key not in human_eval:
            print(f'Skipping {topic}: no matching ref entry')
            continue
        pred = predictions[topic]['prediction']
        topics.append(topic)
        preds.append(pred.replace('<lead>', '').replace('</lead>', ''))
        refs.append(reference_text(human_eval[ref_key], args.ragtime_qa_mode))

    topic_rouge, topic_bertscore = {}, {}
    # ROUGE stays per topic: it is cheap, and per-topic calls avoid any dependence
    # on the aggregator.
    for topic, pred, ref in zip(topics, preds, refs):
        scores = rouge.compute(predictions=[pred], references=[ref])
        topic_rouge[topic] = {
            'rouge1': float(scores['rouge1']),
            'rouge2': float(scores['rouge2']),
            'rougeL': float(scores['rougeL']),
        }

    # BERTScore is scored in one batched call. Without baseline rescaling each
    # pair's F1 depends only on that pair, so batching is numerically identical
    # to one call per topic but avoids reloading the encoder 34 times.
    if topics:
        f1s = bertscore.compute(predictions=preds, references=refs, lang='en',
                                batch_size=args.batch_size)['f1']
        for topic, f1 in zip(topics, f1s):
            topic_bertscore[topic] = {'f1': float(f1)}

    name = os.path.basename(args.model_preds)
    for sub, payload in (('rouge', topic_rouge), ('bertscore', topic_bertscore)):
        d = os.path.join(args.output_dir, sub)
        os.makedirs(d, exist_ok=True)
        json.dump(payload, open(os.path.join(d, name), 'w'), indent=4)
    print(f'{name}: {len(topic_rouge)} topics -> {args.output_dir}/{{rouge,bertscore}}/')


if __name__ == '__main__':
    main()
