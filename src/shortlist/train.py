"""LoRA fine-tune of the cross-encoder on judge labels from the training split.

Settings are fixed in advance (no development labels exist to tune them): rank 8, 2 epochs, batch 16,
learning rate 3e-4, binary cross-entropy against grade / 3.
"""
import random

from shortlist.rankers import CROSS_MODEL, CrossEncoder


def finetune(groups: dict, epochs: int = 2, batch: int = 16, lr: float = 3e-4, seed: int = 13,
             model_name: str = CROSS_MODEL) -> CrossEncoder:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(seed)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = get_peft_model(
        AutoModelForSequenceClassification.from_pretrained(model_name),
        LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.05,
                   target_modules=["query", "value"])).to(device)

    def encode(pairs):
        return tokenizer([j for j, _ in pairs], [r for _, r in pairs], padding=True, truncation=True,
                         max_length=512, return_tensors="pt").to(device)

    data = [((job, text), grade / 3) for job, _, texts, grades in groups.values()
            for text, grade in zip(texts, grades)]
    optimiser = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)
    rng = random.Random(seed)
    model.train()
    for _ in range(epochs):
        rng.shuffle(data)
        for start in range(0, len(data), batch):
            chunk = data[start:start + batch]
            logits = model(**encode([p for p, _ in chunk])).logits[:, 0]
            target = torch.tensor([y for _, y in chunk], dtype=torch.float32, device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            loss.backward()
            optimiser.step()
            optimiser.zero_grad()
    model.eval()

    def predict(pairs):
        out = []
        with torch.no_grad():
            for start in range(0, len(pairs), 64):
                out += model(**encode(pairs[start:start + 64])).logits[:, 0].cpu().tolist()
        return out

    return CrossEncoder(predict, "cross-encoder-lora")
