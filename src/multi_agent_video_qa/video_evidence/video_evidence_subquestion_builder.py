# Copyright 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""
Qwen2.5-VL builder for evidence-oriented video sub-questions.

The builder supports the thesis video evidence construction agent by turning
high-confidence Temporal/Causal questions into grounded intermediate evidence
checks. Video sampling follows the Qwen-VL utility conventions used by the
underlying model stack.
"""

import json
import math
import re
import sys
from pathlib import Path
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from typing import List, Optional, Dict, Any
from PIL import Image


def smart_nframes(ele: Dict[str, Any], total_frames: int, video_fps: float) -> int:
    """Select a frame count compatible with Qwen-VL video processing."""
    FRAME_FACTOR = 2
    FPS = 2.0
    FPS_MIN_FRAMES = 4
    FPS_MAX_FRAMES = 16

    def ceil_by_factor(n, f): return math.ceil(n / f) * f
    def floor_by_factor(n, f): return math.floor(n / f) * f

    if "nframes" in ele:
        nframes = ele["nframes"]
    else:
        fps = ele.get("fps", FPS)
        min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
        max_frames = floor_by_factor(ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames)), FRAME_FACTOR)
        nframes = total_frames / video_fps * fps
        nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
        nframes = floor_by_factor(int(nframes), FRAME_FACTOR)
    return int(nframes)


def load_video_frames(video_path: str, max_frames: Optional[int] = None, fps: Optional[float] = None) -> List[Image.Image]:
    """Load sampled video frames with decord, falling back to OpenCV."""
    try:
        from decord import VideoReader, cpu
        import numpy as np
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=0)
        total_frames = len(vr)
        if total_frames == 0:
            return []
        video_fps = vr.get_avg_fps()
        if video_fps <= 0:
            video_fps = 1.0
        ele = {}
        if max_frames is not None:
            ele["max_frames"] = max_frames
        if fps is not None:
            ele["fps"] = fps
        nframes = smart_nframes(ele, total_frames, video_fps)
        indices = np.linspace(0, total_frames - 1, nframes, dtype=int)
        indices = np.unique(np.clip(indices, 0, total_frames - 1))
        frames = vr.get_batch(indices).asnumpy()
        return [Image.fromarray(f) for f in frames]
    except ImportError:
        print("[Warning] decord not installed, trying OpenCV...")
        return _load_video_frames_opencv(video_path, max_frames, fps)
    except Exception as e:
        print(f"[VideoIO Error] Failed to load '{video_path}': {e}")
        return []


def _load_video_frames_opencv(video_path: str, max_frames: Optional[int] = None, fps: Optional[float] = None) -> List[Image.Image]:
    """OpenCV fallback for environments without decord."""
    try:
        import cv2
        import numpy as np
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if total_frames == 0 or video_fps <= 0:
            cap.release()
            return []
        ele = {}
        if max_frames is not None:
            ele["max_frames"] = max_frames
        if fps is not None:
            ele["fps"] = fps
        nframes = smart_nframes(ele, total_frames, video_fps)
        indices = np.linspace(0, total_frames - 1, nframes, dtype=int)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        cap.release()
        return frames
    except Exception as e:
        print(f"[VideoIO Error] OpenCV fallback failed: {e}")
        return []


class Qwen25VLEvidenceSubquestionBuilder:
    """Qwen2.5-VL evidence sub-question generator."""

    def __init__(self, model_name_or_path: str, use_video_frames: bool = True):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_video_frames = use_video_frames
        print(f"[Qwen25VLEvidenceSubquestionBuilder] Loading model from {model_name_or_path}...")
        print(f"[Qwen25VLEvidenceSubquestionBuilder] Using device: {self.device}")
        self.processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name_or_path,
            torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        )
        self.model.to(self.device)
        self.model.eval()
        total_params = sum(p.numel() for p in self.model.parameters()) / 1e9
        print(f"[Qwen25VLEvidenceSubquestionBuilder] Model parameters: {total_params:.1f}B")
        print(f"[Qwen25VLEvidenceSubquestionBuilder] Model loaded successfully")
        print(f"[Qwen25VLEvidenceSubquestionBuilder] use_video_frames={self.use_video_frames}")

    def _import_process_vision_info(self):
        """Import qwen_vl_utils from the environment or the local fallback path."""
        try:
            from qwen_vl_utils import process_vision_info
            return process_vision_info
        except Exception:
            fallback = Path(__file__).resolve().parents[3] / "third_party" / "qwen-vl-utils" / "src"
            if str(fallback) not in sys.path:
                sys.path.append(str(fallback))
            from qwen_vl_utils import process_vision_info
            return process_vision_info

    def build_subquestions(self, task_type: str, query: str, video_path: str = None, system_prompt: str = None) -> Dict[str, Any]:
        """Generate a plan of evidence-oriented sub-questions."""
        if system_prompt is None:
            system_prompt = self._get_default_prompt(task_type)

        # Prefer the Qwen-VL video channel when video frames are enabled.
        use_video_input = bool(self.use_video_frames and video_path)
        image_inputs = None
        video_inputs = None
        video_kwargs = None

        if use_video_input:
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": video_path,
                            "fps": 2.0,
                            "min_frames": 4,
                            "max_frames": 32,
                            "max_pixels": 100352,
                        },
                        {"type": "text", "text": query},
                    ],
                },
            ]
        else:
            if video_path and not self.use_video_frames:
                print("[Video] Frame input disabled by --use_video_frames=False")
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ]

        try:
            # Format the model conversation.
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            if use_video_input:
                try:
                    process_vision_info = self._import_process_vision_info()
                    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
                    if video_inputs:
                        print(f"[Video] qwen_vl_utils loaded video tensor with {video_inputs[0].shape[0]} frames")
                        mm_kwargs = {k: v[0] for k, v in (video_kwargs or {}).items()}
                        inputs = self.processor(
                            text=[text],
                            images=image_inputs,
                            videos=video_inputs,
                            padding=True,
                            return_tensors="pt",
                            **mm_kwargs,
                        )
                    else:
                        print("[Video] process_vision_info returned empty video, fallback to text-only")
                        inputs = self.processor(
                            text=[text],
                            padding=True,
                            return_tensors="pt"
                        )
                except Exception as e:
                    print(f"[Video] qwen_vl_utils path failed: {e}, fallback to text-only")
                    inputs = self.processor(
                        text=[text],
                        padding=True,
                        return_tensors="pt"
                    )
            else:
                inputs = self.processor(
                    text=[text],
                    padding=True,
                    return_tensors="pt"
                )

            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            input_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=512,
                    temperature=0.3,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                    eos_token_id=self.processor.tokenizer.eos_token_id
                )

            # Decode only newly generated tokens to avoid repeating the prompt.
            generated_ids = outputs[0][input_len:]
            response = self.processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

            # Keep the raw model output visible for prompt/debug inspection.
            print(f"[Raw Output]\n{response}\n[End Raw Output]")

            plan = self._parse_plan(response)
            plan = self._post_process_plan(task_type, query, plan)
            return {"plan": plan, "raw_response": response[:500]}

        except KeyboardInterrupt:
            print("[Warning] Generation interrupted")
            return {"plan": [], "raw_response": "[Interrupted]"}
        except Exception as e:
            print(f"[Error] Generation failed: {e}")
            return {"plan": [], "raw_response": f"[Error: {str(e)[:100]}]"}

    def _extract_json_response(self, response: str) -> str:
        # Keep only newly generated content when the model repeats the prompt.
        if "Return ONLY the JSON object." in response:
            response = response.split("Return ONLY the JSON object.")[-1]
        if "```json" in response:
            parts = response.split("```json")
            response = parts[-1].split("```")[0]
        elif "```" in response:
            parts = response.split("```")
            # Use the first fenced code block.
            if len(parts) > 1:
                response = parts[1]
        return response.strip()

    def _parse_plan(self, response: str) -> list:
        """Parse the tagged plan first, then fall back to JSON-style output."""
        print(f"[Debug] raw_response: {response[:500]}")

        # Method 0: parse the tagged plan protocol.
        try:
            plan_match = re.search(r'<plan>([\s\S]*?)</plan>', response, re.IGNORECASE)
            if plan_match:
                plan_body = plan_match.group(1)
                step_matches = re.findall(
                    r'<step\s+index="(\d+)">([\s\S]*?)</step>',
                    plan_body,
                    re.IGNORECASE
                )

                parsed = []
                for idx_str, step_body in step_matches:
                    q_match = re.search(r'<question>([\s\S]*?)</question>', step_body, re.IGNORECASE)
                    if not q_match:
                        continue
                    question = q_match.group(1).strip()
                    if not question:
                        continue
                    parsed.append({
                        "step": int(idx_str),
                        "question": question
                    })

                # Sort by step and renumber to keep the plan stable.
                if parsed:
                    parsed.sort(key=lambda x: x.get("step", 9999))
                    normalized = []
                    for i, item in enumerate(parsed, 1):
                        normalized.append({"step": i, "question": item["question"]})
                    return normalized

                # Explicit empty-plan tag.
                if "<plan></plan>" in response.replace("\n", "").replace(" ", ""):
                    return []
        except Exception as e:
            print(f"[Debug] Tag parse error: {e}")

        # Normalize common JSON formatting issues.
        def clean_json(s: str) -> str:
            s = re.sub(r"'([^']*?)'", r'"\1"', s)
            s = re.sub(r',\s*}', '}', s)
            s = re.sub(r',\s*]', ']', s)
            s = s.replace('\u201c', '"').replace('\u201d', '"')
            s = s.replace('\u2018', '"').replace('\u2019', '"')
            return s

        # Method 1: match a complete JSON object by brace depth.
        try:
            start = response.find('{')
            if start != -1:
                depth = 0
                for i, c in enumerate(response[start:], start):
                    if c == '{':
                        depth += 1
                    elif c == '}':
                        depth -= 1
                        if depth == 0:
                            json_str = clean_json(response[start:i+1])
                            data = json.loads(json_str)
                            plan = data.get("plan", [])
                            if isinstance(plan, list) and len(plan) > 0:
                                valid = [p for p in plan if isinstance(p, dict) and "question" in p]
                                if valid:
                                    normalized = []
                                    for i, p in enumerate(valid, 1):
                                        normalized.append({"step": i, "question": str(p["question"]).strip()})
                                    return normalized
                            break
        except Exception as e:
            print(f"[Debug] JSON parse error (method1): {e}")

        # Method 2: regex fallback for JSON objects containing a plan field.
        try:
            match = re.search(r'\{[^{}]*"plan"[^{}]*\[.*?\][^{}]*\}', response, re.DOTALL)
            if match:
                json_str = clean_json(match.group(0))
                data = json.loads(json_str)
                plan = data.get("plan", [])
                if isinstance(plan, list) and len(plan) > 0:
                    valid = [p for p in plan if isinstance(p, dict) and "question" in p]
                    if valid:
                        normalized = []
                        for i, p in enumerate(valid, 1):
                            normalized.append({"step": i, "question": str(p["question"]).strip()})
                        return normalized
        except Exception as e:
            print(f"[Debug] JSON parse error (method2): {e}")

        return []

    def _get_default_prompt(self, task_type: str) -> str:
        if task_type == "Temporal":
            return self._prompt_temporal()
        elif task_type == "Causal":
            return self._prompt_causal()
        else:
            return self._prompt_descriptive()

    def _normalize_text(self, text: str) -> str:
        return re.sub(r'\s+', ' ', str(text).strip().lower())

    def _is_near_duplicate_question(self, query: str, question: str) -> bool:
        query_norm = self._normalize_text(query).rstrip('?.!')
        question_norm = self._normalize_text(question).rstrip('?.!')
        if not query_norm or not question_norm:
            return False
        if query_norm == question_norm:
            return True
        overlap = len(set(query_norm.split()) & set(question_norm.split())) / max(1, len(set(query_norm.split())))
        return overlap >= 0.9

    def _post_process_plan(self, task_type: str, query: str, plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not plan:
            return []

        filtered = []
        for item in plan:
            question = str(item.get("question", "")).strip()
            if not question:
                continue
            if self._is_near_duplicate_question(query, question):
                continue
            filtered.append({"step": len(filtered) + 1, "question": question})

        if task_type in {"Temporal", "Causal"} and len(filtered) == 1:
            single_q = self._normalize_text(filtered[0]["question"])
            if any(phrase in single_q for phrase in [
                "what happens after",
                "what happens to",
                "what does the person do",
                "what is the person doing",
                "why does this happen"
            ]):
                return []

        return filtered

    def _prompt_descriptive(self) -> str:
        return (
            "You are a Video Task Decomposer.\n"
            "Task type: DESCRIPTIVE.\n"
            "Descriptive questions can usually be answered directly from visible content without decomposition.\n"
            "Use BOTH the user's question and the visual content of the video. Do not ignore either one.\n"
            "If useful decomposition is not needed, output exactly: <plan></plan>\n"
            "Return ONLY the tagged output with no explanation and no extra text."
        )

    def _prompt_temporal(self) -> str:
        return (
            "You are a Video Task Decomposer.\n\n"
            "Task type: TEMPORAL.\n\n"
            "Your job is to decompose the user's question into 2-4 short sub-questions only when decomposition is supported by visible temporal evidence in the video.\n\n"
            "You must use BOTH:\n"
            "1. the user's question\n"
            "2. the visual content of the video\n\n"
            "Do not ignore the question. Do not ignore the video.\n"
            "However, the video is the grounding source: do not create sub-questions from the wording of the question alone.\n\n"
            "Goal:\n"
            "Create sub-questions that check answer-critical temporal evidence in the video, such as:\n"
            "- the relevant state or action before a key event\n"
            "- the relevant state or action after a key event\n"
            "- what visibly changes over time\n"
            "- what happens at the key moment needed to answer the question\n"
            "- the order, count, duration, or final outcome of visible events\n\n"
            "Requirements for each sub-question:\n"
            "- It must be directly grounded in something visually observable in the video.\n"
            "- It must be directly useful for answering the original question.\n"
            "- It must stay focused on the same entities, actions, and events mentioned in the original question.\n"
            "- It must ask about one observable fact only.\n"
            "- It must not require outside knowledge, hidden intention, or textual guesswork.\n"
            "- It must not introduce new objects, people, events, intentions, or assumptions that are not grounded in the question or visible in the video.\n\n"
            "Important rules:\n"
            "- Do NOT repeat or paraphrase the original question as a sub-question.\n"
            "- A single sub-question that only restates the original question is not a valid decomposition.\n"
            "- Use decomposition only if the answer requires checking at least two distinct temporal evidence points in the video.\n"
            "- Prefer at least two distinct checks, such as a prior event/state and a later event/state, when the video supports them.\n"
            "- Prioritize the change, transition, count, or key event most critical for answering the original question, not peripheral details.\n"
            "- If one candidate sub-question is only weakly related to the final answer, replace it with a more answer-critical temporal check.\n"
            "- Do NOT ask generic questions such as:\n"
            "  \"What is happening in the video?\"\n"
            "  \"What does the person do?\"\n"
            "  \"What happens next?\"\n"
            "  unless the wording is tied to a specific entity or event from the original question and a visible temporal check.\n"
            "- If you cannot identify at least two distinct answer-critical temporal evidence points in the video, output an empty plan.\n"
            "- If useful decomposition is not supported by visible video evidence, output an empty plan.\n\n"
            "Output format:\n"
            "Return ONLY the following tagged format, with no explanation and no extra text.\n\n"
            "<plan>\n"
            "<step index=\"1\"><question>...</question></step>\n"
            "...\n"
            "</plan>\n\n"
            "Use 2 to 4 <step> entries only.\n\n"
            "If no useful decomposition is needed, output exactly:\n"
            "<plan></plan>"
        )

    def _prompt_causal(self) -> str:
        return (
            "You are a Video Task Decomposer.\n\n"
            "Task type: CAUSAL.\n\n"
            "Your job is to decompose the user's question into 2-4 short sub-questions only when the reason, cause, purpose, or effect can be supported by visible evidence in the video.\n\n"
            "You must use BOTH:\n"
            "1. the user's question\n"
            "2. the visual content of the video\n\n"
            "Do not ignore the question. Do not ignore the video.\n"
            "However, the video is the grounding source: do not create sub-questions from the wording of the question alone.\n\n"
            "Goal:\n"
            "Create sub-questions that gather visible evidence for causal reasoning by checking:\n"
            "- the visible trigger or key action\n"
            "- the relevant object, interaction, or constraint\n"
            "- the visible consequence or result\n"
            "- the goal-relevant evidence that helps explain why the event or action happens\n\n"
            "Requirements for each sub-question:\n"
            "- It must be directly grounded in something visually observable in the video, or in directly visible evidence from the video.\n"
            "- It must be directly useful for answering the original question.\n"
            "- It must stay focused on the same entities, actions, and events mentioned in the original question.\n"
            "- It must ask about one observable fact only.\n"
            "- It must not require outside knowledge, hidden intention, mind reading, or textual guesswork.\n"
            "- It must not introduce new objects, people, events, intentions, or assumptions that are not grounded in the question or visible in the video.\n\n"
            "Important rules:\n"
            "- Do NOT repeat or paraphrase the original question as a sub-question.\n"
            "- A single sub-question that only restates the original question is not a valid decomposition.\n"
            "- Sub-questions should gather visible evidence for the cause, reason, purpose, or effect, not restate the final why-question.\n"
            "- Prefer evidence about trigger, constraint, obstacle, goal-relevant interaction, or visible consequence over simple before/after narration.\n"
            "- Do NOT ask abstract why-questions as sub-questions.\n"
            "- Do NOT rely on common sense, hidden intention, or textual phrasing alone.\n"
            "- Avoid using one sub-question only to ask what happened before and another only to ask what happened after, unless those events directly provide visible evidence for the cause.\n"
            "- At least one sub-question should target the most likely visible evidence that explains why the event or action happens.\n"
            "- Do NOT answer the original question directly.\n"
            "- Do NOT ask subjective or mind-reading questions.\n"
            "- Do NOT ask generic questions such as:\n"
            "  \"What is happening in the video?\"\n"
            "  \"What does the person do?\"\n"
            "  \"Why does this happen?\"\n"
            "  unless the wording is tied to a specific visible event and a visible evidence check.\n"
            "- If the reason cannot be supported by directly visible evidence in the video, output an empty plan.\n"
            "- If useful decomposition is not supported by visible video evidence, output an empty plan.\n\n"
            "Output format:\n"
            "Return ONLY the following tagged format, with no explanation and no extra text.\n\n"
            "<plan>\n"
            "<step index=\"1\"><question>...</question></step>\n"
            "...\n"
            "</plan>\n\n"
            "Use 2 to 4 <step> entries only.\n\n"
            "If no useful decomposition is needed, output exactly:\n"
            "<plan></plan>"
        )
