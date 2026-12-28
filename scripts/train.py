"""Обучение классификаторов CEFR на общих внешних фолдах."""
import argparse
import gc
import hashlib
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

from baseline import DATA, ROOT, SEED, load_data, report

# Модель, эпохи, learning rate, размер микробатча, накопление градиента
CONFIG = {
    "rubert": ("DeepPavlov/rubert-base-cased", 5, 4e-5, 4, 1),
    "rubert_stable": ("DeepPavlov/rubert-base-cased", 5, 2e-5, 8, 1),
    "roberta": ("ai-forever/ruRoberta-large", 5, 5e-6, 4, 1),
    "embedding": ("Qwen/Qwen3-Embedding-0.6B", 3, 1e-4, 4, 4),
    "qwen4": ("Qwen/Qwen3-4B-Base", 3, 1e-4, 4, 4),
    "qwen8": ("Qwen/Qwen3-8B-Base", 3, 1e-4, 2, 8),
}


class Thresholds(nn.Module):
    """Пять возрастающих порогов для единой оценки сложности текста."""
    def __init__(self):
        super().__init__()
        self.start = nn.Parameter(torch.tensor(-2.0))
        self.gaps = nn.Parameter(torch.full((4,), 0.541325))

    def forward(self, score):
        cuts = self.start + F.pad(F.softplus(self.gaps).cumsum(0), (1, 0))
        return score - cuts


def classifier(source, name, ordinal, pad_id):
    quant = name in ("qwen4", "qwen8")
    kwargs = {"num_labels": 1 if ordinal else 6, "pad_token_id": pad_id}
    if quant:
        from transformers import BitsAndBytesConfig
        kwargs.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["score"]))
    model = AutoModelForSequenceClassification.from_pretrained(source, **kwargs)
    if not quant:
        model.to("cuda")
    if quant or name == "embedding":
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        model.config.use_cache = False
        if quant:
            model = prepare_model_for_kbit_training(model)
        model = get_peft_model(model, LoraConfig(
            task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"], modules_to_save=["score"]))
    return model


def run_fold(args, source, tokenizer, texts, labels, folds, k, *, class_weights=None):
    set_seed(SEED + k)
    _, epochs, lr, batch, accum = CONFIG[args.model]
    torch.cuda.reset_peak_memory_stats()
    model = classifier(source, args.model, args.ordinal, tokenizer.pad_token_id)
    params = [p for p in model.parameters() if p.requires_grad]
    if args.ordinal:
        thresholds = Thresholds().cuda()
        params.extend(thresholds.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    train = np.flatnonzero(folds != k)
    test = np.flatnonzero(folds == k)
    if class_weights is not None:
        assert not args.ordinal and accum == 1
        class_weights = torch.as_tensor(class_weights, dtype=torch.float32, device="cuda")
    scheduler = None
    if args.model == "rubert_stable":
        steps = epochs * math.ceil(len(train) / (batch * accum))
        warmup = math.ceil(steps * 0.1)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup, steps)
        print(f"fold={k} batch={batch} peak_lr={lr} warmup={warmup} steps={steps}", flush=True)
    rng = np.random.default_rng(SEED + k)

    def forward(idx):
        inputs = tokenizer(texts[idx].tolist(), padding=True, truncation=True,
                           max_length=128, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            raw = model(**inputs).logits.float()
        return thresholds(raw) if args.ordinal else raw

    start = time.perf_counter()
    for epoch in range(1 if args.smoke else epochs):
        model.train()
        rng.shuffle(train)
        losses = []
        for pos in range(0, len(train), batch * accum):
            step = train[pos:pos + batch * accum]
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, len(step), batch):
                idx = step[i:i + batch]
                logits = forward(idx)
                y = torch.as_tensor(labels[idx], device="cuda")
                if args.ordinal:
                    target = y[:, None] > torch.arange(5, device="cuda")
                    loss = F.binary_cross_entropy_with_logits(logits, target.float())
                else:
                    loss = F.cross_entropy(logits, y, weight=class_weights)
                (loss * len(idx) / len(step)).backward()
                losses.append(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if args.model in ("qwen4", "qwen8") and not args.smoke:
                step_no = pos // (batch * accum) + 1
                if step_no == 1 or step_no % 25 == 0:
                    print(f"fold={k} epoch={epoch+1} step={step_no} loss={loss.item():.4f} "
                          f"peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB "
                          f"time={time.perf_counter()-start:.1f}s", flush=True)
            if scheduler is not None:
                scheduler.step()
            if args.smoke and len(losses) >= 3 * accum:
                break
        avg = torch.stack(losses).mean().item()
        print(f"fold={k} epoch={epoch+1} loss={avg:.4f} "
              f"peak={torch.cuda.max_memory_allocated()/2**30:.2f} GiB "
              f"time={time.perf_counter()-start:.1f}s", flush=True)
    model.eval()
    preds = []
    # В пробном режиме используем только обучающие примеры.
    indices = train[:batch] if args.smoke else test
    with torch.no_grad():
        for i in range(0, len(indices), batch):
            logits = forward(indices[i:i + batch])
            assert torch.isfinite(logits).all()
            pred = (logits > 0).sum(1) if args.ordinal else logits.argmax(1)
            preds.extend(pred.tolist())
    return preds


@torch.inference_mode()
def frozen_lr(source, tokenizer, texts, labels, folds):
    from sklearn.linear_model import LogisticRegression
    from transformers import AutoModel

    model = AutoModel.from_pretrained(source, dtype=torch.bfloat16).cuda().eval()
    vectors = []
    for i in range(0, len(texts), 32):
        inputs = tokenizer(texts[i:i + 32].tolist(), padding=True, truncation=True,
                           max_length=128, return_tensors="pt").to("cuda")
        # При дополнении слева последний токен каждой строки завершает текст.
        assert inputs.attention_mask[:, -1].all()
        hidden = model(**inputs, use_cache=False).last_hidden_state
        vectors.append(F.normalize(hidden[:, -1].float(), dim=1).cpu())
        if i % 1024 == 0:
            print(f"encoded={i + len(hidden)}/{len(texts)}", flush=True)
    x = torch.cat(vectors).numpy()
    assert np.isfinite(x).all() and len(x) == len(labels)
    print("Embeddings:", x.shape, flush=True)
    pred = np.full_like(labels, -1)
    for k in range(5):
        test = folds == k
        lr = LogisticRegression(max_iter=1000)
        lr.fit(x[~test], labels[~test])
        pred[test] = lr.predict(x[test])
        print(f"fold={k} test={test.sum()} iterations={lr.n_iter_}", flush=True)
    report("embedding_lr", labels, pred, folds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=CONFIG)
    parser.add_argument("--frozen-lr", action="store_true", help="Qwen3-Embedding без дообучения + логистическая регрессия")
    parser.add_argument("--ordinal", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Пропустить завершённые фолды")
    parser.add_argument("--smoke", action="store_true", help="Три шага без оценки на тесте")
    args = parser.parse_args()
    if args.frozen_lr and (args.model != "embedding" or args.ordinal or args.smoke or args.resume):
        parser.error("Используйте train.py embedding --frozen-lr без других флагов")
    texts, labels = load_data()
    rows, groups, folds = np.loadtxt(DATA / "folds.csv", delimiter=",", skiprows=1,
                                    dtype=int, unpack=True)
    assert np.array_equal(rows, np.arange(len(labels))) and set(folds) == set(range(5))
    assert len(set(zip(groups, folds))) == len(set(groups))
    path = ROOT / "models" / ("rubert" if args.model == "rubert_stable" else args.model)
    local = any((path / file).exists() for file in (
        "pytorch_model.bin", "model.safetensors", "model.safetensors.index.json"))
    source = path if local else CONFIG[args.model][0]
    tokenizer = AutoTokenizer.from_pretrained(source)
    if args.model == "embedding":
        # Конечный <|endoftext|> должен участвовать в классификации.
        tokenizer.pad_token = "<|im_end|>"
        tokenizer.padding_side = "left"
        if args.frozen_lr:
            frozen_lr(source, tokenizer, texts, labels, folds)
            return
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    name = args.model + ("_ordinal" if args.ordinal else "_ce")
    dest = ROOT / "results" / name
    version = hashlib.sha256(Path(__file__).read_bytes() + folds.tobytes()).hexdigest()
    pred = np.full_like(labels, -1)
    for k in range(5):
        saved = dest / f"fold_{k}.npz"
        if args.resume and not args.smoke and saved.exists():
            with np.load(saved) as previous:
                if previous["version"].item() == version:
                    pred[folds == k] = previous["values"]
                    continue
        values = run_fold(args, source, tokenizer, texts, labels, folds, k)
        if args.smoke:
            print("Smoke OK", name)
            return
        pred[folds == k] = values
        dest.mkdir(exist_ok=True, parents=True)
        np.savez(saved, version=version, values=values)
        gc.collect()
        torch.cuda.empty_cache()
    report(name, labels, pred, folds)


if __name__ == "__main__":
    main()
