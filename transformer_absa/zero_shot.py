"""Training-free ABSA baseline: fixed label descriptions and encoder cosine similarity."""

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from absa.core.evaluation import scores, targets
from absa.models.svm import ASPECTS
from experiment01.metrics import measure
from training.data import read_split, sha256
from training.models import choose_device
from transformer_absa.common import MODELS, fresh_directory, write_csv, write_json
from transformer_absa.preprocessing import TextProcessor
from transformer_absa.runtime import hardware

ASPECT_TEXT = {
    "BATTERY": "pin và thời lượng sử dụng pin",
    "CAMERA": "camera và chất lượng ảnh chụp",
    "DESIGN": "thiết kế và ngoại hình điện thoại",
    "FEATURES": "các tính năng của điện thoại",
    "GENERAL": "điện thoại nói chung",
    "PERFORMANCE": "hiệu năng và tốc độ xử lý",
    "PRICE": "giá bán và giá trị so với số tiền bỏ ra",
    "SCREEN": "màn hình và chất lượng hiển thị",
    "SER&ACC": "dịch vụ bán hàng và phụ kiện",
    "STORAGE": "bộ nhớ và dung lượng lưu trữ",
}
# Fixed before evaluation; never selected or tuned using Test labels.
LABEL_TEMPLATES = (
    ("absent", "Người dùng không đề cập đến {aspect}."),
    ("Positive", "Người dùng hài lòng về {aspect}."),
    ("Negative", "Người dùng thất vọng về {aspect}."),
    ("Neutral", "Người dùng mô tả {aspect} một cách trung tính."),
)


def descriptions():
    return [
        template.format(aspect=ASPECT_TEXT[aspect])
        for aspect in ASPECTS
        for _, template in LABEL_TEMPLATES
    ]


def embeddings(model, tokenizer, processor, texts, device, batch_size, max_length):
    """Same mean pooling as the supervised baseline; no gradients or parameter updates."""
    values = []
    model.requires_grad_(False)
    model.eval()
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), batch_size), desc="Encoding", leave=False):
            block = processor.process(texts[start : start + batch_size])
            encoded = tokenizer(
                block, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            )
            ids = encoded["input_ids"].to(device)
            mask = encoded["attention_mask"].to(device)
            hidden = model(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
            weight = mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weight).sum(1) / weight.sum(1).clamp_min(1)
            pooled = torch.nn.functional.normalize(pooled.float(), dim=-1)
            values.append(pooled.cpu().numpy())
    return np.concatenate(values)


def decode(review_embeddings, label_embeddings):
    """Choose one of four statuses per aspect, without a fitted head or threshold."""
    if review_embeddings.ndim != 2 or label_embeddings.shape != (40, review_embeddings.shape[1]):
        raise ValueError("Expected review embeddings [N,H] and forty label embeddings [40,H].")
    if not np.isfinite(review_embeddings).all() or not np.isfinite(label_embeddings).all():
        raise ValueError("Nonfinite embeddings.")
    labels = label_embeddings.reshape(10, 4, -1)
    similarity = np.einsum("nh,akh->nak", review_embeddings, labels)
    detected = (similarity.argmax(-1) != 0).astype(int)
    # SC-gold ignores the absent decision, just as the supervised SC head does.
    raw_sentiments = similarity[:, :, 1:].argmax(-1)
    return detected, raw_sentiments, similarity


def evaluate(args):
    output = fresh_directory(args.output)
    frame = read_split(args.data)
    source_rows = len(frame)
    if args.limit is not None:
        frame = frame.head(args.limit)
    spec = MODELS[args.model_name]
    device = choose_device(args.device)
    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(
        spec["identifier"],
        revision=spec["revision"],
        cache_dir=args.hf_cache,
        trust_remote_code=False,
        use_fast=args.model_name != "phobert",
    )
    model, loading = AutoModel.from_pretrained(
        spec["identifier"],
        revision=spec["revision"],
        cache_dir=args.hf_cache,
        trust_remote_code=False,
        add_pooling_layer=False,
        attn_implementation="eager",
        torch_dtype=torch.float32,
        output_loading_info=True,
    )
    missing = set(loading.get("missing_keys", [])) & set(dict(model.named_parameters()))
    if missing:
        raise ValueError(f"Pretrained checkpoint is missing encoder parameters: {sorted(missing)}")
    if args.max_length > model.config.max_position_embeddings - 2:
        raise ValueError("max-length exceeds encoder positional limit.")
    model.to(device).requires_grad_(False).eval()
    processor = TextProcessor(spec["preprocessing"], args.text_cache, args.vncorenlp_dir)
    prompts = descriptions()
    prototype = embeddings(
        model, tokenizer, processor, prompts, device, args.batch_size, args.max_length
    )
    reviews = embeddings(
        model, tokenizer, processor, list(frame.comment), device, args.batch_size, args.max_length
    )
    detected, raw_sentiments, similarity = decode(reviews, prototype)
    gold_aspects, gold_sentiments = targets(frame.label)
    metrics = measure(gold_aspects, gold_sentiments, detected, raw_sentiments)
    per_aspect = metrics.pop("per_aspect")
    masked = np.where(detected, raw_sentiments, -1)
    legacy = scores(gold_aspects, gold_sentiments, detected, masked)
    metrics["sc_end_to_end_macro_f1"] = legacy["sc_end_to_end_three_polarities_macro_f1"] / 100
    metrics.update(
        model=args.model_name,
        samples=len(frame),
        method="zero_shot_cosine_v1",
        metric_scale="fractions 0..1",
    )
    write_json(output / "metrics.json", metrics)
    write_csv(output / "per_aspect.csv", per_aspect)
    np.savez_compressed(
        output / "predictions.npz",
        gold_aspects=gold_aspects,
        gold_sentiments=gold_sentiments,
        predicted_aspects=detected,
        raw_sentiments=raw_sentiments,
        cosine_similarities=similarity,
        source_row_positions=np.arange(len(frame)),
    )
    metadata = dict(
        method="zero_shot_cosine_v1",
        pretrained=spec,
        data=str(args.data),
        data_sha256=sha256(args.data),
        source_rows=source_rows,
        evaluated_rows=len(frame),
        subset_limit=args.limit,
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        encoder_fine_tuned=False,
        classifier_trained=False,
        thresholds_tuned=False,
        pooling="Mean over non-padding tokens, including special tokens; L2 normalization",
        decision="Per aspect: argmax cosine over absent/Positive/Negative/Neutral; ties prefer earlier labels",
        sc_gold_decision="Argmax among the three sentiments, ignoring the absent score",
        score_kind="cosine similarity, not calibrated probability",
        aspects=list(ASPECTS),
        label_order=[name for name, _ in LABEL_TEMPLATES],
        label_descriptions=prompts,
        preprocessing=processor.spec,
        max_length=args.max_length,
        hardware=hardware(device),
        caveat="Fixed embedding-similarity baseline, not a pretrained ABSA classifier. F1 depends on the descriptions/decoder; these base encoders are not specifically trained for sentence cosine similarity.",
    )
    write_json(output / "protocol.json", metadata)
    write_json(output / "status.json", dict(status="complete", samples=len(frame)))
    print(
        f"{args.model_name} ZERO-SHOT | ACD macro={metrics['acd_macro_f1'] * 100:.2f}% | "
        f"SC end-to-end macro={metrics['sc_end_to_end_macro_f1'] * 100:.2f}% | "
        f"SC gold={metrics['sc_gold_macro_f1'] * 100:.2f}% | Pair micro={metrics['pair_micro_f1'] * 100:.2f}%"
    )
    print("Saved:", output)
    return metrics
