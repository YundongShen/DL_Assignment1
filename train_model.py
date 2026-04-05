#!/usr/bin/env python3
"""Train RNN Language Model on the provided dataset"""

import sys
sys.path.insert(0, '/proj/test_extender/DP_AS1/a1_1')

import torch
from torch.utils.data import Dataset
from A1_skeleton import build_tokenizer, A1RNNModel, A1RNNModelConfig, A1Trainer
import os

print("=" * 70)
print("Training RNN Language Model on Real Dataset")
print("=" * 70)

# ============================================================================
# Step 1: Load text dataset
# ============================================================================
print("\n[Step 1] Loading datasets...")

train_file = '/proj/test_extender/DP_AS1/a1_1/train.txt'
val_file = '/proj/test_extender/DP_AS1/a1_1/val.txt'

# Read training texts
with open(train_file, 'r', encoding='utf-8') as f:
    all_train_texts = [line.strip() for line in f if line.strip()]

with open(val_file, 'r', encoding='utf-8') as f:
    all_val_texts = [line.strip() for line in f if line.strip()]

# Use subset for faster training on CPU
train_texts = all_train_texts[:5000]  # Use first 5000 for demo
val_texts = all_val_texts[:1000]      # Use first 1000 for demo

print(f"✓ Training texts: {len(train_texts)} examples (subset for CPU)")
print(f"✓ Validation texts: {len(val_texts)} examples (subset for CPU)")

# Show sample
print(f"\nSample training text: {train_texts[0][:80]}...")
print(f"Sample validation text: {val_texts[0][:80]}...")

# ============================================================================
# Step 2: Build tokenizer from training data
# ============================================================================
print("\n[Step 2] Building tokenizer...")

tokenizer = build_tokenizer(
    train_file=train_file,
    max_voc_size=5000,        # Vocabulary size
    model_max_length=128      # Max sequence length
)

print(f"✓ Tokenizer built")
print(f"  - Vocabulary size: {len(tokenizer)}")
print(f"  - Max length: {tokenizer.model_max_length}")
print(f"  - PAD token ID: {tokenizer.pad_token_id}")

# ============================================================================
# Step 3: Create dataset class
# ============================================================================
print("\n[Step 3] Creating dataset objects...")

class TextDataset(Dataset):
    def __init__(self, texts):
        self.texts = texts
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        return self.texts[idx]

train_dataset = TextDataset(train_texts)
eval_dataset = TextDataset(val_texts)

print(f"✓ Train dataset: {len(train_dataset)} examples")
print(f"✓ Eval dataset: {len(eval_dataset)} examples")

# ============================================================================
# Step 4: Create model
# ============================================================================
print("\n[Step 4] Creating RNN model...")

config = A1RNNModelConfig(
    vocab_size=len(tokenizer),
    embedding_size=128,
    hidden_size=256
)
model = A1RNNModel(config)

print(f"✓ Model created")
print(f"  - Vocab size: {config.vocab_size}")
print(f"  - Embedding dim: {config.embedding_size}")
print(f"  - Hidden size: {config.hidden_size}")

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"  - Total parameters: {total_params:,}")

# ============================================================================
# Step 5: Setup training arguments
# ============================================================================
print("\n[Step 5] Setting up training arguments...")

class TrainingArguments:
    def __init__(self):
        self.optim = 'adamw_torch'
        self.eval_strategy = 'epoch'
        self.use_cpu = True  # Force CPU (GPU unavailable)
        self.no_cuda = True
        self.learning_rate = 0.001
        self.num_train_epochs = 1  # Reduce to 1 epoch for CPU
        self.per_device_train_batch_size = 16  # Reduce batch size for CPU
        self.per_device_eval_batch_size = 32
        self.output_dir = '/proj/test_extender/DP_AS1/model_output'
        os.makedirs(self.output_dir, exist_ok=True)

args = TrainingArguments()

print(f"✓ Training arguments configured")
print(f"  - Learning rate: {args.learning_rate}")
print(f"  - Epochs: {args.num_train_epochs}")
print(f"  - Train batch size: {args.per_device_train_batch_size}")
print(f"  - Eval batch size: {args.per_device_eval_batch_size}")
print(f"  - Output dir: {args.output_dir}")

# ============================================================================
# Step 6: Setup trainer and training
# ============================================================================
print("\n[Step 6] Starting training...")
print("=" * 70)

trainer = A1Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer
)

# Run training
trainer.train()

print("=" * 70)

# ============================================================================
# Step 7: Verify saved model
# ============================================================================
print("\n[Step 7] Verifying saved model...")

model_files = os.listdir(args.output_dir)
print(f"✓ Files in output directory: {model_files}")

# Try to load the saved model
loaded_model = A1RNNModel.from_pretrained(args.output_dir)
print(f"✓ Model successfully loaded from {args.output_dir}")

# ============================================================================
# Step 8: Test inference with loaded model
# ============================================================================
print("\n[Step 8] Testing inference with loaded model...")

test_texts = [
    "the quick brown fox",
    "hello world",
    "machine learning is fun"
]

for text in test_texts:
    with torch.no_grad():
        tokenized = tokenizer(text, truncation=True, padding=True, return_tensors='pt')
        input_ids = tokenized['input_ids']
        output = loaded_model(input_ids)
    
    print(f"\n  Input: '{text}'")
    print(f"  Input IDs shape: {input_ids.shape}")
    print(f"  Output logits shape: {output.logits.shape}")
    print(f"  Next token logits (position 1): {output.logits[0, 1, :5].tolist()}")

print("\n" + "=" * 70)
print("✓ Training Complete!")
print("=" * 70)
