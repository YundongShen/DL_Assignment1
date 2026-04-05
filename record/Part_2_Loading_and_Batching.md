# Part 2: Loading the text files and creating batches

## Overview
Part 2 introduces HuggingFace Datasets library and PyTorch DataLoader for efficient data loading and batching. **Note: This part is optional and not required for submission, but provides essential infrastructure for Part 4 training.**

---

## Task 2.1: Loading the texts

### Objective
Load text data from training and validation files using HuggingFace Datasets library, then clean by removing empty lines.

### Implementation

**Load datasets from files**:
```python
from datasets import load_dataset

TRAIN_FILE = '/proj/test_extender/DP_AS1/a1_1/train.txt'
VAL_FILE = '/proj/test_extender/DP_AS1/a1_1/val.txt'

dataset = load_dataset('text', data_files={'train': TRAIN_FILE, 'val': VAL_FILE})
```

**Access datasets**:
```python
# Access training set
train_dataset = dataset['train']

# Access validation set
val_dataset = dataset['val']

# Access individual instance (8th text in training set)
text_8 = dataset['train'][8]
print(text_8)  # {'text': '...some paragraph text...'}
```

**Remove empty lines**:
```python
# Filter out empty lines
dataset = dataset.filter(lambda x: x['text'].strip() != '')
```

### Data Format

**Dataset Structure**:
- Each instance is a dictionary with key `'text'`
- Value contains a Wikipedia paragraph (or other text)

Example:
```python
{
    'train': [
        {'text': 'The quick brown fox...'},
        {'text': 'Machine learning is...'},
        {'text': ''},  # Empty line (will be filtered)
        ...
    ],
    'val': [
        {'text': 'Natural language processing...'},
        ...
    ]
}
```

### Expected Data Sizes

**After loading and filtering**:
- Training instances: ~147,000
- Validation instances: ~18,000
- Note: Exact numbers may vary based on data version

### HuggingFace Datasets Features

- **Arrow Format**: Internally uses Arrow for memory efficiency
- **Python-like Interface**: Can be accessed like regular Python lists
- **Lazy Loading**: Data is loaded on-demand, not all at once
- **Built-in Methods**: `filter()`, `map()`, `select()` etc.

### Optional: Working with Smaller Datasets

For development/testing, work with subset of data:
```python
from torch.utils.data import Subset

# Keep only first 1000 instances of each split
for sec in ['train', 'val']:
    dataset[sec] = Subset(dataset[sec], range(1000))
```

Benefits:
- ✅ Faster iteration during development
- ✅ Test code with manageable data size
- ✅ Debug issues more quickly

### Common Issues and Solutions

| Issue | Solution |
|-------|----------|
| FileNotFoundError | Verify file paths are correct |
| Memory overflow with large dataset | Use `Subset()` to test with smaller data |
| Unexpected empty records | Apply `filter()` to remove empty texts |
| Dataset access is slow | Use `set_format('torch')` for Arrow optimization |

---

## Task 2.2: Iterating through the datasets

### Objective
Create batches from datasets using PyTorch DataLoader for efficient parallel processing.

### Implementation

**Create DataLoader**:
```python
from torch.utils.data import DataLoader

# Training DataLoader with shuffling
train_loader = DataLoader(
    dataset['train'],
    batch_size=32,        # Process 32 examples per batch
    shuffle=True          # Shuffle order during training
)

# Validation DataLoader (typically no shuffling)
val_loader = DataLoader(
    dataset['val'],
    batch_size=32,
    shuffle=False
)
```

**Iterate through batches**:
```python
# Iterate through training batches
for batch_idx, batch in enumerate(train_loader):
    print(f"Batch {batch_idx}:")
    print(f"  Type: {type(batch)}")
    print(f"  Keys: {batch.keys()}")
    print(f"  Batch size: {len(batch['text'])}")
    print(f"  First text: {batch['text'][0][:100]}...")
    
    if batch_idx >= 2:  # Show first 3 batches only
        break
```

**Expected output format**:
```python
Batch 0:
  Type: <class 'dict'>
  Keys: dict_keys(['text'])
  Batch size: 32
  First text: "The quick brown fox jumped over the lazy dog. ..."
```

### DataLoader Parameters

| Parameter | Description | Example |
|-----------|-------------|---------|
| `dataset` | Dataset to load from | `dataset['train']` |
| `batch_size` | Number of examples per batch | `32` |
| `shuffle` | Whether to randomize order | `True` for training, `False` for validation |
| `num_workers` | Parallel loading threads | `0` (single thread), `4` (4 threads) |
| `drop_last` | Drop incomplete last batch | `True` or `False` |

### Sanity Check

**Verify first batch**:
```python
# Get first batch
for batch in train_loader:
    print("First batch:")
    print(f"  Number of texts: {len(batch['text'])}")
    print(f"  Batch keys: {batch.keys()}")
    print(f"  First text (first 200 chars):")
    print(f"    {batch['text'][0][:200]}")
    break
```

Expected checks:
- ✅ Number of texts equals batch_size
- ✅ Keys include 'text'
- ✅ Text content is non-empty strings
- ✅ All texts in batch are from dataset

### Common DataLoader Usage Patterns

**Training loop pattern**:
```python
num_epochs = 3
for epoch in range(num_epochs):
    for batch_idx, batch in enumerate(train_loader):
        texts = batch['text']
        
        # TODO: Tokenize texts
        # TODO: Forward pass through model
        # TODO: Backward pass and optimization
        
        if (batch_idx + 1) % 100 == 0:
            print(f"Epoch {epoch+1}, Batch {batch_idx+1}")
```

**Evaluation pattern**:
```python
model.eval()
with torch.no_grad():
    for batch in val_loader:
        texts = batch['text']
        # TODO: Tokenize texts
        # TODO: Forward pass for evaluation
```

### Performance Considerations

**Batch Size Trade-offs**:
- Larger batch size → better GPU utilization, but more memory
- Smaller batch size → gradient updates more frequently
- Typical range: 16-64 for NLP tasks

**Shuffling**:
- Training: Always shuffle to avoid bias
- Validation/Test: No shuffle (consistent order)

**Num Workers**:
- `num_workers=0`: Single thread (default)
- `num_workers>0`: Parallel loading (faster but more memory)

### Optional: Advanced HuggingFace Integration

For full HuggingFace alignment (not required):

```python
# Method 1: Tokenize datasets directly
def tokenize_function(examples):
    return tokenizer(examples['text'], truncation=True, padding='max_length')

dataset_tokenized = dataset.map(tokenize_function, batched=True)

# Method 2: Use DataCollator (automatic batching and padding)
from transformers import DataCollatorForLanguageModeling

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False  # Set True for masked language modeling
)

train_loader = DataLoader(
    dataset_tokenized['train'],
    batch_size=32,
    collate_fn=data_collator,
    shuffle=True
)
```

Benefits:
- ✅ Automatic tokenization of batches
- ✅ Consistent padding handling
- ✅ HuggingFace trainer compatibility

---

## Integration with Part 1 and Part 4

### Data Flow
```
train.txt, val.txt (raw text files)
    ↓
[Task 2.1] Load with Datasets library
    ↓
raw_dataset with ~147k training, ~18k validation texts
    ↓
[Task 2.1] Filter empty lines
    ↓
cleaned_dataset
    ↓
[Task 2.2] Create DataLoader with batch_size=32
    ↓
data batches: {'text': [text1, text2, ..., text32]}
    ↓
[Part 4] Training Loop
    - Tokenize batch using Part 1 A1Tokenizer
    - Forward pass through A1RNNModel
    - Compute loss and backprop
```

### Usage in Part 4

```python
# Part 1: Create tokenizer
tokenizer = build_tokenizer('train.txt', max_voc_size=10000)

# Part 2: Load and batch data
from datasets import load_dataset
dataset = load_dataset('text', data_files={'train': TRAIN_FILE, 'val': VAL_FILE})
dataset = dataset.filter(lambda x: x['text'].strip() != '')

train_loader = DataLoader(dataset['train'], batch_size=32, shuffle=True)
val_loader = DataLoader(dataset['val'], batch_size=32, shuffle=False)

# Part 4: Training (simplified)
model = A1RNNModel(config)
trainer = A1Trainer(model, args, dataset['train'], dataset['val'], tokenizer)

for batch in train_loader:
    texts = batch['text']
    # Tokenize using Part 1 tokenizer
    input_ids = tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
    # Forward pass and training...
```

---

## Key Takeaways

### Part 2.1 - Data Loading
- ✅ Use HuggingFace Datasets for standard NLP workflow
- ✅ Arrow format provides memory efficiency
- ✅ Filter empty lines for data quality
- ✅ Can subset data for development/testing

### Part 2.2 - Batching
- ✅ PyTorch DataLoader handles batching automatically
- ✅ Shuffle training data but not validation
- ✅ Batch size affects memory and training dynamics
- ✅ Easy iteration over batches in training loops

### Why This Matters
- HuggingFace Datasets is industry standard for NLP
- Efficient batching is critical for GPU utilization
- Proper data handling prevents overfitting and memory issues
- Foundation for Part 4 training pipeline

---

## Status
ℹ️ **PART 2 - OPTIONAL DOCUMENTATION**
- Task 2.1 ✅ Explained
- Task 2.2 ✅ Explained
- Implementation: Not required for submission
- **Ready for Part 4: Training (when needed)**
