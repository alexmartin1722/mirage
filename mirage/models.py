from typing import List, Optional, Tuple, Union, Dict

from mirage.prompts import (
    CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT
)


import torch
import logging

from vllm import LLM, SamplingParams
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info

logger = logging.getLogger(__name__)

class Text2TextHfScorer():
    def __init__(self):
        pass


class Text2TextVLLMScorer():
    def __init__(
        self, 
        model_name: str,
        vlm_config: Optional[Dict] = None,
    ):
        self.model_name = model_name
        self.visible_devices = torch.cuda.device_count()
        self.llm = LLM(
            model=model_name,
            enable_prefix_caching=True,
            tensor_parallel_size=self.visible_devices,
            gpu_memory_utilization=0.9,
        )
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=10,
        )

    def score(
        self, 
        prompts,
        system_prompt: str = CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    ):
        
        all_messages = []
        
        for prompt in prompts:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                # enable_thinking=False
            )
            all_messages.append(prompt)
            # all_messages.append(messages)

        


        outputs = self.llm.generate(all_messages, sampling_params=self.sampling_params)
        return [output.outputs[0].text for output in outputs]
    


class Text2VideoHfScorer():
    def __init__(self):
        pass


class Text2VideoVLLMScorer():
    def __init__(
        self, 
        model_name: str,
        max_videos: int = 1,
        max_retries: int = 10,
    ):
        self.model_name = model_name
        self.max_videos = max_videos
        self.max_retries = max_retries
        self.visible_devices = torch.cuda.device_count()
        self.llm = LLM(
            model=model_name,
            tensor_parallel_size=self.visible_devices,
            gpu_memory_utilization=0.9,
            limit_mm_per_prompt={"video": max_videos},
        )
        self.processor = AutoProcessor.from_pretrained(
            "Qwen/Qwen2.5-VL-3B-Instruct",
            use_fast=False
        )
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=10,
        )

    def score_potential_oom(
        self, 
        prompt: str, # no batched inference in oom version cuz y make life difficult
        video_paths: List[str],
        system_prompt: str = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    ):
        assert len(video_paths) <= self.max_videos, \
            f"Number of videos {len(video_paths)} exceeds max_videos {self.max_videos}"
        
        fps = 1
        max_retries = self.max_retries
        while True:
            if max_retries <= 0:
                raise RuntimeError(f"Max retries exceeded for video fps reduction, lowest fps tried was {fps}")
            max_retries -= 1
            try:
                video_messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": [
                        {"type": "text", "text": prompt},
                        *[
                            {
                                "type": "video",
                                "video": video_path,
                                "fps": fps,
                            } for video_path in video_paths
                        ]
                    ]}
                ]
                messages = video_messages
                prompt = self.processor.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                image_inputs, video_inputs = process_vision_info(messages)
                mm_data = {}
                if video_inputs is not None:
                    mm_data["video"] = video_inputs
                llm_inputs = {
                    "prompt": prompt,
                    "multi_modal_data": mm_data,
                }
                outputs = self.llm.generate([llm_inputs], sampling_params=self.sampling_params)
                return [o.outputs[0].text for o in outputs]
            except:
                logger.warning(f"OOM with fps={fps}, reducing fps and retrying...")
                fps = fps / 2

        

    def score(
        self,
        prompts: List[str],
        context_path: str,
        system_prompt: str = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    ):
        all_llm_inputs = []
        for prompt in prompts:
            video_messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "video",
                        "video": context_path,
                        "fps": 0.25
                    }
                ]}
            ]
            messages = video_messages
            processed_prompt = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            try:
                image_inputs, video_inputs = process_vision_info(messages)
            except:
                return ["no" for _ in prompts]
            mm_data = {}
            if video_inputs is not None:
                mm_data["video"] = video_inputs
            llm_inputs = {
                "prompt": processed_prompt,
                "multi_modal_data": mm_data,
            }
            all_llm_inputs.append(llm_inputs)
        outputs = self.llm.generate(all_llm_inputs, sampling_params=self.sampling_params)
        return [o.outputs[0].text for o in outputs]

class CLUEScorer():
    def __init__(self, unli_config:dict):
        self.model_name = "CLUE"
        self.modality = unli_config["modality"]
        if self.modality == "video":
            self.build_messages = PromptBuilder.build_messages_vl
        elif self.modality == "audio":
            self.build_messages = PromptBuilder.build_messages_audio
        elif self.modality == "text":
            self.build_messages = PromptBuilder.build_messages_text
        else:
            raise ValueError(f"Invalid modality: {self.modality}")
        self.model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(unli_config["model_path"], torch_dtype="auto",device_map="auto",attn_implementation="flash_attention_2",)
        self.unli_config = unli_config
        self.processor = Qwen2_5OmniProcessor.from_pretrained(unli_config["model_path"])
        self.process_mm_info = process_mm_info
        self.model = PeftModel.from_pretrained(self.model,  unli_config["lora_path"])

    def process_data(self, llm_inputs: list[dict[str, any]]) -> list[dict[str, any]]:

        if self.modality == 'text':
            USE_AUDIO_IN_VIDEO = False
            text = self.processor.apply_chat_template(llm_inputs, add_generation_prompt=True, tokenize=False)

            inputs = self.processor(text=text, return_tensors="pt", padding=True)
            inputs = inputs.to(self.model.device).to(self.model.dtype)
        elif self.modality == 'audio':
            USE_AUDIO_IN_VIDEO = True
            text = self.processor.apply_chat_template(llm_inputs, add_generation_prompt=True, tokenize=False)
            audios, images, videos = self.process_mm_info(llm_inputs, use_audio_in_video=USE_AUDIO_IN_VIDEO)

            inputs = self.processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=USE_AUDIO_IN_VIDEO)
            inputs = inputs.to(self.model.device).to(self.model.dtype)
        elif self.modality == 'video':
            USE_AUDIO_IN_VIDEO = False

            text = self.processor.apply_chat_template(llm_inputs, add_generation_prompt=True, tokenize=False)
            audios, images, videos = self.process_mm_info(llm_inputs, use_audio_in_video=USE_AUDIO_IN_VIDEO)

            inputs = self.processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=USE_AUDIO_IN_VIDEO)
            inputs = inputs.to(self.model.device).to(self.model.dtype)
        elif self.modality == 'omni':
            try:
                USE_AUDIO_IN_VIDEO = True
                text = self.processor.apply_chat_template(llm_inputs, add_generation_prompt=True, tokenize=False)
                audios, images, videos = self.process_mm_info(llm_inputs, use_audio_in_video=USE_AUDIO_IN_VIDEO)
                inputs = self.processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=USE_AUDIO_IN_VIDEO)
                inputs = inputs.to(self.model.device).to(self.model.dtype)
            except:
                USE_AUDIO_IN_VIDEO = False
                text = self.processor.apply_chat_template(llm_inputs, add_generation_prompt=True, tokenize=False)
                audios, images, videos = self.process_mm_info(llm_inputs, use_audio_in_video=USE_AUDIO_IN_VIDEO)
                inputs = self.processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=USE_AUDIO_IN_VIDEO)
                inputs = inputs.to(self.model.device).to(self.model.dtype)

        outputs = self.model(**inputs)
        logits = outputs.logits

        return logits


    def score(self, claims: List[str], contexts: List[str]):
        scores = []
        if self.modality == "text":
            for claim, context in tqdm(zip(claims, contexts),  desc="Processing text"):
                llm_inputs = self.build_messages(claim, context)
                logits = self.process_data(llm_inputs)
                score = logits.detach().cpu()[0]
                scores.append(extract_answer(score, self.processor))
        elif self.modality == "audio":
            for claim, context in tqdm(zip(claims, contexts), desc="Processing audio"):
                llm_inputs = self.build_messages(claim, context)
                logits = self.process_data(llm_inputs)
                score = logits.detach().cpu()[0]
                scores.append(extract_answer(score, self.processor))
        elif self.modality == "video":
            for claim, context in tqdm(zip(claims, contexts),  desc="Processing video"):
                llm_inputs = self.build_messages(claim, context)
                logits = self.process_data(llm_inputs)
                score = logits.detach().cpu()[0]
                scores.append(extract_answer(score, self.processor))
        return scores


class Qwen3_5_Text2TextScorer():
    def __init__(
        self,
        model_name: str,
        enable_thinking: bool = False
    ):
        self.model_name = model_name
        self.enable_thinking = enable_thinking
        self.visible_devices = torch.cuda.device_count()
        self.llm = LLM(
            model=model_name,
            enable_prefix_caching=True,
            tensor_parallel_size=self.visible_devices,
            gpu_memory_utilization=0.9,
        )
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1000,
        )

    def score(
        self,
        prompts,
        system_prompt: str = CLAIM_VERIFICATION_TEXT_SYSTEM_PROMPT,
    ):
        all_messages = []
        for prompt in prompts:
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ]
            all_messages.append(messages)

        outputs = self.llm.chat(all_messages, sampling_params=self.sampling_params, chat_template_kwargs={"enable_thinking": self.enable_thinking})

        return [output.outputs[0].text for output in outputs]

class Qwen3_5_Text2VideoScorer():
    def __init__(
        self,
        model_name: str,
        allowed_local_media_path: str = '/',
        enable_thinking: bool = True,
    ):
        self.model_name = model_name
        self.visible_devices = torch.cuda.device_count()
        self.enable_thinking = enable_thinking
        self.llm = LLM(
            model=model_name,
            enable_prefix_caching=True,
            tensor_parallel_size=self.visible_devices,
            gpu_memory_utilization=0.9,
            allowed_local_media_path=allowed_local_media_path,

        )
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1000,
        )

    def score(
        self,
        prompts,
        context_path: str,
        system_prompt: str = CLAIM_VERIFICATION_VIDEOS_SYSTEM_PROMPT,
    ):
        all_messages = []
        if not context_path.startswith("file://"):
            context_path = f"file://{context_path}"
        for prompt in prompts:
            
            content = {"type": "text", "text": prompt}
            video_content = {"type": "video_url", "video_url": {"url": context_path}}
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": [video_content, content]}
            ]
            mm_processor_kwargs = {"fps": 1}
            all_messages.append(messages)
        outputs = self.llm.chat(all_messages, sampling_params=self.sampling_params, mm_processor_kwargs=mm_processor_kwargs, chat_template_kwargs={"enable_thinking": self.enable_thinking})
        return [output.outputs[0].text for output in outputs]
