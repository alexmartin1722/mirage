import os
from typing import List, Dict, Any, Tuple

from .prompts import *
import torch
import torch.nn.functional as F

from transformers import Qwen2_5OmniProcessor


def _sanity_check_sources(
    sources: List[str],
):
    valid_source = [False] * len(sources)
    for i, source in enumerate(sources):
        valid_source[i] = os.path.exists(source)

    unvalidated_sources = [s for i, s in enumerate(sources) if not valid_source[i]]
    if len(unvalidated_sources) > 0:
        raise ValueError(f"The following sources do not exist: {unvalidated_sources}")

def extract_answer(logits: torch.Tensor,processor: Qwen2_5OmniProcessor) -> str:

    new_token_num = 100
    new_token_prefix = "<CON_{idx}>"
    logits = logits[-1,:]
    CONF_tokens = [new_token_prefix.format(idx=idx) for idx in range(new_token_num)]

    CONF_logits = logits[processor.tokenizer.convert_tokens_to_ids(CONF_tokens)]

    logprob = F.log_softmax(CONF_logits, dim=-1)
    probabilities = torch.exp(logprob)
    scale_values = torch.linspace(0.0, 1.0, new_token_num).to(logits.device)
    pred_scores = (probabilities * scale_values).sum(dim=-1)

    return pred_scores.item()

class PromptBuilder:
    @staticmethod

    def build_messages_vl(claim: str, video_path: str) -> list[dict[str, any]]:
        return [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": NLI_SYSTEM_PROMPT,
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": NLI_PROMPT.format(text=claim),
                    },
                    {
                        "type": "video",
                        "video": video_path,
                        "resized_height": 128,
                        "resized_width": 128,
                        "fps": 0.5,
                    },
                ],
            }
        ]

    def build_messages_audio(claim: str, audio_path: str) -> list[dict[str, any]]:
        return [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": NLI_SYSTEM_PROMPT_AUDIO,
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": NLI_PROMPT_AUDIO.format(text=claim),
                    },
                    {
                        "type": "audio",
                        "audio": audio_path,
                    },
                ],
            }
        ]

    def build_messages_text(claim: str, sentence: str) -> list[dict[str, any]]:
        return [
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": NLI_SYSTEM_PROMPT_TEXT,
                    }
                ]
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": NLI_PROMPT_TEXT.format(sentence=sentence, claim=claim),
                    }
                ]
            }
        ]


