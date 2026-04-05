#!/bin/bash
#SBATCH --gpus=1
#SBATCH -t 02:00:00
#SBATCH -J dl4nlp_training
#SBATCH --output=/proj/test_extender/DP_AS1/training.log

echo "=========================================="
echo "Part 4 Training: RNN Language Model"
echo "GPU: ENABLED | Dataset: FULL"
echo "=========================================="

cd /proj/test_extender/DP_AS1

# Use explicit path to venv Python
VENV_PYTHON="/proj/test_extender/DP_AS1/.venv/bin/python"

echo "Using Python: $VENV_PYTHON"
$VENV_PYTHON --version

# Disable CUDA warnings for compatibility
export TORCH_CUDA_ARCH_LIST="7.0 7.5 8.0"
export CUDA_VISIBLE_DEVICES=0
export TF_CPP_MIN_LOG_LEVEL=3

# Execute training script
$VENV_PYTHON << 'TRAINING_EOF'
import sys
sys.path.insert(0, '/proj/test_extender/DP_AS1/a1_1')

import torch
from torch.utils.data import Dataset
from A1_skeleton import build_tokenizer, A1RNNModel, A1RNNModelConfig, A1Trainer
import os
import warnings

warnings.filterwarnings('ignore')

print("=" * 70)
print("Part 4 Training: RNN Language Model")
print("=" * 70)
print(f"\nGPU Status:")
print(f"  Available: {torch.cuda.is_available()}")
print(f"  Device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'N/A'}")

# ============================================================================
# Step 1: Load FULL training data (NO SUBSETTING)
# ============================================================================
print("\n[Step 1] Loading FULL datasets...")

train_file = '/proj/test_extender/DP_AS1/a1_1/train.txt'
val_file = '/proj/test_extender/DP_AS1/a1_1/val.txt'

with open(train_file, 'r', encoding='utf-8') as f:
    train_texts = [line.strip() for line in f if line.strip()]

with open(val_file, 'r', encoding='utf-8') as f:
    val_texts = [line.strip() for line in f if line.strip()]

print(f"  ✓ Training examples: {len(train_texts)}")
print(f"  ✓ Validation examples: {len(val_texts)}")

# ============================================================================
# Step 2: Build tokenizer (Part 1)
# ============================================================================
print("\n[Step 2] Building tokenizer (Part 1)...")

tokenizer = build_tokenizer(
    train_file=train_file,
    max_voc_size=5000,
    model_max_length=128
)

print(f"  ✓ Vocabulary size: {len(tokenizer)}")

# ============================================================================
# Step 3: Create dataset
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

# ============================================================================
# Step 4: Create model (Part 3)
# ============================================================================
print("\n[Step 4] Creating RNN model (Part 3)...")

config = A1RNNModelConfig(
    vocab_size=len(tokenizer),
    embedding_size=128,
    hidden_size=256
)
model = A1RNNModel(config)

total_params = sum(p.numel() for p in model.parameters())
print(f"  ✓ Model parameters: {total_params:,}")

# ============================================================================
# Step 5: Setup training (Part 4)
# ============================================================================
print("\n[Step 5] Setting up training (Part 4)...")

class TrainingArguments:
    def __init__(self):
        self.optim = 'adamw_torch'
        self.eval_strategy = 'epoch'
        self.use_cpu = False  # GPU only
        self.no_cuda = False
        self.learning_rate = 1e-3
        self.num_train_epochs = 1
        self.per_device_train_batch_size = 64
        self.per_device_eval_batch_size = 128
        self.output_dir = '/proj/test_extender/DP_AS1/model_output_trained'
        os.makedirs(self.output_dir, exist_ok=True)

args = TrainingArguments()

print(f"  ✓ Learning rate: {args.learning_rate}")
print(f"  ✓ Epochs: {args.num_train_epochs}")
print(f"  ✓ Train batch size: {args.per_device_train_batch_size}")
print(f"  ✓ Output dir: {args.output_dir}")

# ============================================================================
# Step 6: Train (Part 4 - A1Trainer.train())
# ============================================================================
print("\n[Step 6] Initializing A1Trainer...")

trainer = A1Trainer(
    model=model,
    args=args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    tokenizer=tokenizer
)

print("\n" + "=" * 70)
print("Starting Training (Part 4 - A1Trainer.train())")
print("=" * 70)

trainer.train()

# ============================================================================
# Step 7: Verify
# ============================================================================
print("\n[Step 7] Verifying saved model...")

model_files = os.listdir(args.output_dir)
print(f"  ✓ Saved files: {model_files}")

loaded_model = A1RNNModel.from_pretrained(args.output_dir)
print(f"  ✓ Model successfully loaded")

print("\n" + "=" * 70)
print("✓ Training COMPLETED")
print("=" * 70)

TRAINING_EOF

echo "Training job finished"
