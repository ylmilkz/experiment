import argparse
import json
import time
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import BASE, PRETRAINED, RUN, DATASET_NAME, SETTINGS, DEFAULT_DEVICE
from dataprocessing.input_quality import image_issue
from utils import records, save_json


def score_images(device=DEFAULT_DEVICE, limit=0, batch_size=8):
    if DATASET_NAME != "gossipcop" or SETTINGS.get("input_policy") not in ("legacy-repaired-v1", "legacy-data-repaired-v1"):
        raise ValueError("Scoring requires the repaired GossipCop input policy")
    model = CLIPModel.from_pretrained(PRETRAINED / "clip-vit-base-patch32", local_files_only=True).to(device).eval()
    processor = CLIPProcessor.from_pretrained(PRETRAINED / "clip-vit-base-patch32", local_files_only=True)
    counts = Counter()
    started = time.monotonic()
    for split, item, record in records("train" if limit else None, limit):
        ready = all(image_issue(image) or (image.get("clip_score_source") == "clip_title_cosine" and image.get("clip_score_model") == "clip-vit-base-patch32") for image in record.get("images", []))
        if ready:
            counts["resumed_news"] += 1
            continue
        eligible = []
        for image in record.get("images", []):
            issue = image_issue(image)
            image["input_usable"] = issue is None
            if issue:
                image["input_issue"] = issue
                counts["excluded_interface_images"] += 1
                continue
            eligible.append(image)
        for start in range(0, len(eligible), batch_size):
            block = eligible[start:start + batch_size]
            pictures, accepted = [], []
            for image in block:
                try:
                    with Image.open(image["path"]) as value:
                        image.update(width=value.width, height=value.height)
                        if value.width <= 8 and value.height <= 8:
                            image.update(input_usable=False, input_issue="tracking_pixel")
                            counts["tracking_pixels"] += 1
                            continue
                        pictures.append(value.convert("RGB").copy())
                    accepted.append(image)
                except (OSError, ValueError) as exc:
                    image.update(input_usable=False, input_issue="unreadable_image")
                    counts["unreadable_images"] += 1
            if not pictures:
                continue
            inputs = processor(text=[record["title"]], images=pictures, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
            with torch.inference_mode():
                output = model(**inputs)
                similarities = (output.image_embeds @ output.text_embeds.T)[:, 0].float().cpu().tolist()
            for image, value in zip(accepted, similarities):
                if not -1.001 <= value <= 1.001:
                    raise ValueError("Invalid CLIP cosine similarity")
                image.update(clip_score=value, clip_score_source="clip_title_cosine", clip_score_model="clip-vit-base-patch32")
                counts["scored_images"] += 1
            for picture in pictures:
                picture.close()
        record.setdefault("preprocessing", {})["image_input_policy"] = "clip-title-and-interface-filter-v1"
        save_json(BASE / item["path"], record)
        counts["completed_news"] += 1
        if counts["completed_news"] % 100 == 0 or counts["completed_news"] == 1:
            print(json.dumps(dict(counts, seconds=round(time.monotonic() - started, 2))), flush=True)
    print(json.dumps(dict(counts, status="PASS", seconds=round(time.monotonic() - started, 2))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--image-batch-size", type=int, default=8)
    args = parser.parse_args()
    score_images(args.device, args.limit, args.image_batch_size)
