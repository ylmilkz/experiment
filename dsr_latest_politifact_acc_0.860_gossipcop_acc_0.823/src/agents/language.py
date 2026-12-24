import re
import json
import os
from config import PRETRAINED, RUN, SETTINGS, DEFAULT_DEVICE

# Import Prompts
from agents.prompts import BKI_PROMPT, NAV_PROMPT, NAV_INTERFACE

# Parse mixed format LLM output
def json_response(text):
    text = text.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        lines = text.splitlines()
        if not lines[-1].strip() == fence:
            raise ValueError("Unclosed JSON fence")
        text = "\n".join(lines[1:-1]).strip()
    decoder = json.JSONDecoder()
    objects = []
    while text:
        value, end = decoder.raw_decode(text)
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object")
        objects.append(value)
        text = text[end:].strip()
    if not objects:
        raise ValueError("Empty JSON response")
    if len(objects) == 1:
        return objects[0]
    if any(x.get("decision") != "continue" or not isinstance(x.get("candidates"), list) for x in objects):
        if all(x == objects[0] for x in objects):
            return objects[0]
        raise ValueError("Conflicting multi-object navigation response")
    unique = {}
    for obj in objects:
        for item in obj["candidates"]:
            key = json.dumps(item, sort_keys=True)
            unique.setdefault(key, item)
    return {"decision": "continue", "candidates": list(unique.values())}

class ChoiceTrie:
    def __init__(self, sequences, eos_token_id, prompt_length):
        self.root = {}
        self.eos = int(eos_token_id)
        self.prompt_length = prompt_length
        for sequence in sequences:
            node = self.root
            for token in sequence:
                node = node.setdefault(int(token), {})
            node[None] = True

    def allowed(self, batch_id, input_ids):
        node = self.root
        for token in input_ids[self.prompt_length:].tolist():
            if int(token) not in node:
                raise ValueError("Invalid constrained decoding prefix")
            node = node[int(token)]
        allowed = [key for key in node if key is not None]
        if None in node:
            allowed.append(self.eos)
        if not allowed:
            raise ValueError("No valid constrained continuation")
        return allowed

def image_content(image_paths):
    from PIL import Image, ImageOps
    content = []
    for path in image_paths:
        value = str(path)
        with Image.open(path) as image:
            width, height = image.size
            if max(width, height) >= 200 * min(width, height):
                target_width = max(width, (height + 198) // 199)
                target_height = max(height, (width + 198) // 199)
                left = (target_width - width) // 2
                top = (target_height - height) // 2
                border = (left, top, target_width - width - left, target_height - height - top)
                value = ImageOps.expand(image.convert("RGB"), border=border, fill="white")
        content.append({"type": "image", "image": value, "max_pixels": SETTINGS["max_pixels"]})
    return content

class VisionLanguage:
    def __init__(self, device=DEFAULT_DEVICE):
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
        self.device = device
        # SDPA implementation for Turing architecture acceleration
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(PRETRAINED / SETTINGS["vlm"], quantization_config=quant, dtype=torch.float16, attn_implementation="sdpa", device_map={"": device}, local_files_only=True, cache_dir=RUN / "cache/hf")
        self.model.eval()
        self.model.requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(PRETRAINED / SETTINGS["vlm"], local_files_only=True)
        self.call_count = 0
        self.call_budget = int(os.environ.get("DSR_VLM_CALL_BUDGET", "0"))

    def reset_call_count(self):
        self.call_count = 0

    def _record_call(self, kind):
        if self.call_budget > 0 and self.call_count >= self.call_budget:
            raise RuntimeError("VLM call budget exhausted: " + str(self.call_budget))
        self.call_count += 1

    def inputs(self, image_paths, text, system_prompt=None):
        import torch
        from qwen_vl_utils import process_vision_info
        # 1. Process Image Nodes
        content = image_content(image_paths)
        # 2. Process Text Nodes
        content.append({"type": "text", "text": text})
        messages = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + [{"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = process_vision_info(messages)
        inputs = self.processor(text=[prompt], images=images, videos=videos, padding=True, return_tensors="pt").to(self.device)
        return inputs

    def generate(self, image_paths, text, max_tokens, system_prompt=None):
        import torch
        self._record_call("generate")
        inputs = self.inputs(image_paths, text, system_prompt)
        if SETTINGS.get("legacy_full_text"):
            maximum = getattr(self.model.config, "max_position_embeddings", None)
            if maximum is not None and inputs.input_ids.shape[1] + max_tokens > maximum:
                raise ValueError("Context window exceeded")
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True)
        return self.processor.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()

    def choose(self, image_paths, text, choices, system_prompt=None):
        import torch
        self._record_call("choose")
        if not choices or len(set(choices)) != len(choices):
            raise ValueError("Constrained choices must be nonempty and unique")
        inputs = self.inputs(image_paths, text, system_prompt)
        tokenizer = self.processor.tokenizer
        sequences = [tokenizer.encode(choice, add_special_tokens=False) for choice in choices]
        trie = ChoiceTrie(sequences, tokenizer.eos_token_id, inputs.input_ids.shape[1])
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max(map(len, sequences)) + 1, do_sample=False, use_cache=True,
                                      prefix_allowed_tokens_fn=trie.allowed, eos_token_id=tokenizer.eos_token_id)
        answer = tokenizer.decode(out[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        if answer not in choices:
            raise ValueError("Constrained decoder did not finish a valid menu choice")
        return answer

    def clear_image_cache(self):
        self._batch_image_cache = None

    def _prepare_batch_request(self, request, cache_images):
        import copy
        from pathlib import Path
        from qwen_vl_utils import process_vision_info
        image_paths = request["images"]
        content = [{"type": "image", "image": str(p), "max_pixels": SETTINGS["max_pixels"]} for p in image_paths]
        content.append({"type": "text", "text": request["text"]})
        system = request.get("system_prompt")
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        key = (SETTINGS["max_pixels"], tuple((str(Path(p).resolve()), Path(p).stat().st_size, Path(p).stat().st_mtime_ns) for p in image_paths))
        previous = getattr(self, "_batch_image_cache", None)
        hit = bool(cache_images and image_paths and previous is not None and previous["key"] == key)
        processor = self.processor
        if hit:
            images, videos = previous["vision"]
            processor = copy.copy(self.processor)
            processor._process_images = lambda *args, **kwargs: previous["processed"]
        else:
            images, videos = process_vision_info(messages)
            if cache_images and image_paths:
                processor = copy.copy(self.processor)
                original = self.processor._process_images
                entry = {"key": key, "vision": (images, videos)}
                def process_images(*args, **kwargs):
                    value = original(*args, **kwargs)
                    entry["processed"] = value
                    return value
                processor._process_images = process_images
        inputs = processor(text=[prompt], images=images, videos=videos, padding=True, return_tensors="pt")
        if cache_images and image_paths and not hit:
            self._batch_image_cache = entry
        return inputs, hit

    def prepare_batch(self, requests, cache_images=False):
        import torch
        from transformers import BatchFeature
        if not 1 <= len(requests) <= 4:
            raise ValueError("Navigation supports batches of one to four")
        prepared = [self._prepare_batch_request(request, cache_images) for request in requests]
        rows = [row for row, _ in prepared]
        keys = set(rows[0])
        sequence_keys = {"input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"}
        image_keys = {"pixel_values", "image_grid_thw"}
        if any(set(row) != keys for row in rows) or keys - sequence_keys - image_keys:
            raise ValueError("Unsupported mixed input fields")
        width = max(row["input_ids"].shape[1] for row in rows)
        pad_id = self.processor.tokenizer.pad_token_id
        if pad_id is None:
            raise ValueError("Batch padding token is missing")
        output = {}
        for key in keys:
            if key in sequence_keys:
                fill = pad_id if key == "input_ids" else 0
                output[key] = torch.cat([torch.nn.functional.pad(row[key], (width - row[key].shape[1], 0), value=fill) for row in rows], dim=0)
            else:
                output[key] = torch.cat([row[key] for row in rows], dim=0)
        self.last_prepare_profile = {
            "image_cache_hits": sum(hit for _, hit in prepared),
            "input_tokens": [int(row["attention_mask"].sum()) for row in rows]
        }
        return BatchFeature(output)

    def generate_batch(self, requests, max_tokens, cache_images=False, profile=False, stopping_criteria=None):
        import time
        import torch
        self._record_call("generate_batch")
        cuda = torch.device(self.device).type == "cuda"
        def synchronize():
            if cuda:
                torch.cuda.synchronize(self.device)
        synchronize()
        started = time.perf_counter()
        inputs = self.prepare_batch(requests, cache_images)
        prepared = time.perf_counter()
        inputs = inputs.to(self.device)
        synchronize()
        transferred = time.perf_counter()
        forwards, vision = [], []
        handles = []
        def instrument(module, events):
            pending = []
            def before(_module, _args):
                begin = torch.cuda.Event(enable_timing=True)
                begin.record()
                pending.append(begin)
            def after(_module, _args, _output):
                end = torch.cuda.Event(enable_timing=True)
                end.record()
                events.append((pending.pop(), end))
            handles.extend([module.register_forward_pre_hook(before), module.register_forward_hook(after)])
        if profile and cuda:
            instrument(self.model, forwards)
            instrument(self.model.model.visual, vision)
        try:
            with torch.inference_mode():
                options = {"stopping_criteria": stopping_criteria} if stopping_criteria is not None else {}
                out = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False, use_cache=True, **options)
            synchronize()
        finally:
            for handle in handles:
                handle.remove()
        generated = time.perf_counter()
        output_ids = out[:, inputs.input_ids.shape[1]:]
        texts = [text.strip() for text in self.processor.batch_decode(output_ids, skip_special_tokens=True)]
        finished = time.perf_counter()
        self.last_batch_profile = {
            **self.last_prepare_profile, "batch_size": len(requests),
            "prepare_seconds": prepared - started, "transfer_seconds": transferred - prepared,
            "generate_seconds": generated - transferred, "decode_seconds": finished - generated,
            "total_seconds": finished - started,
            "prefill_forward_gpu_seconds": forwards[0][0].elapsed_time(forwards[0][1]) / 1000 if forwards else None,
            "decode_gpu_seconds": sum(a.elapsed_time(b) for a, b in forwards[1:]) / 1000 if forwards else None,
            "vision_gpu_seconds": sum(a.elapsed_time(b) for a, b in vision) / 1000 if vision else None,
            "generated_steps": output_ids.shape[1]
        }
        return texts

class TextEmbedding:
    def __init__(self, device=DEFAULT_DEVICE):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.device = device
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        self.model = AutoModelForCausalLM.from_pretrained(PRETRAINED / SETTINGS["encoder"], quantization_config=quant, dtype=torch.float16, device_map={"": device}, local_files_only=True, cache_dir=RUN / "cache/hf")
        self.model.eval()
        self.model.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(PRETRAINED / SETTINGS["encoder"], local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def encode(self, texts):
        import torch
        tokens = self.tokenizer(texts, padding=True, truncation=False, return_special_tokens_mask=True, return_tensors="pt")
        if tokens.input_ids.shape[1] > SETTINGS["encoding_max_tokens"]:
            raise ValueError("Background exceeds encoding token budget")
        specials = tokens.pop("special_tokens_mask")
        mask = tokens.attention_mask.bool() & ~specials.bool()
        if not mask.any(dim=1).all():
            raise ValueError("Empty background token mask")
        tokens = tokens.to(self.device)
        with torch.inference_mode():
            hidden = self.model.model(**tokens, use_cache=False).last_hidden_state.float()
            m = mask.to(self.device).unsqueeze(-1)
            vec = (hidden * m).sum(1) / m.sum(1)
        vec = vec.cpu().float()
        if vec.shape[1] != 3584 or not torch.isfinite(vec).all() or not (vec.norm(dim=1) > 0).all():
            raise ValueError("Invalid background embedding")
        return vec
