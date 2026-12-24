import gc


def generate_with_body_budget(vlm, images, prompt, max_tokens, body, system_prompt=None):
    tokenizer = vlm.processor.tokenizer
    ids = tokenizer.encode(body, add_special_tokens=False)
    budget = len(ids)
    while True:
        retained = body if budget == len(ids) else tokenizer.decode(ids[:budget], skip_special_tokens=True)
        request = prompt.replace(body, retained, 1) if body else prompt
        try:
            text = vlm.generate(images, request, max_tokens, system_prompt=system_prompt)
            vlm.last_body_context = {"original_tokens": len(ids), "retained_tokens": budget, "truncated": budget < len(ids)}
            return text, retained
        except Exception as exc:
            message = str(exc).lower()
            limited = "out of memory" in message or "context window exceeded" in message
            if not limited or budget <= 128:
                raise
            budget = max(128, budget // 2)
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
