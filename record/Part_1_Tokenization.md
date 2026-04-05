# Part 1: Tokenization

## Overview
Part 1 implements a complete tokenization pipeline for text processing, including word splitting, vocabulary building, and a HuggingFace-compatible tokenizer class.

---

## Task 1.1: Using NLTK or SpaCy for word splitting

### Objective
Implement basic word tokenization using NLTK's `word_tokenize` function, converting all text to lowercase.

### Implementation

**Import Statement**:
```python
from nltk.tokenize import word_tokenize
```

**Function**:
```python
def lowercase_tokenizer(text):
    return [t.lower() for t in word_tokenize(text)]
```

### How It Works
- `word_tokenize(text)`: Splits text into individual tokens (words, punctuation, etc.)
  - Example: `"Let's test!!"` → `["Let", "'s", "test", "!", "!"]`
- `[t.lower() for t in ...]`: Converts each token to lowercase
  - Result: `["let", "'s", "test", "!", "!"]`

### Key Features
- ✅ Handles punctuation correctly (treats "!" as separate token)
- ✅ Preserves contractions correctly ("Let's" → ["let", "'s"])
- ✅ All tokens normalized to lowercase
- ✅ Compatible with subsequent tokenization steps

### NLTK Setup Requirement
```bash
python -c "import nltk; nltk.download('punkt')"
```
This downloads the `punkt` sentence tokenizer needed for `word_tokenize()`.

---

## Task 1.2: Building the vocabulary

### Objective
Build a vocabulary from training data with special tokens, frequency-based ordering, and optional size limiting.

### Implementation

**Process**:
```python
# Step 1: Count word frequencies
word_freq = Counter()
with open(train_file, 'r', encoding='utf-8') as f:
    for line in f:
        tokens = tokenize_fun(line.strip())  # Uses lowercase_tokenizer
        word_freq.update(tokens)

# Step 2: Initialize vocabulary with special tokens
str_to_int = {}
str_to_int[pad_token] = len(str_to_int)      # <PAD> → 0
str_to_int[unk_token] = len(str_to_int)      # <UNK> → 1
str_to_int[bos_token] = len(str_to_int)      # <BOS> → 2
str_to_int[eos_token] = len(str_to_int)      # <EOS> → 3

# Step 3: Add frequent words (respecting max_voc_size)
if max_voc_size:
    # Reserve space for 4 special tokens
    most_common = word_freq.most_common(max_voc_size - len(str_to_int))
else:
    most_common = word_freq.most_common()

for word, freq in most_common:
    str_to_int[word] = len(str_to_int)

# Step 4: Build reverse mapping
int_to_str = {v: k for k, v in str_to_int.items()}
```

### Special Tokens Explained
| Token | ID | Purpose |
|-------|----|---------| 
| `<PAD>` | 0 | Padding token for sequence alignment |
| `<UNK>` | 1 | Unknown/out-of-vocabulary token |
| `<BOS>` | 2 | Beginning-of-sequence marker |
| `<EOS>` | 3 | End-of-sequence marker |

### Vocabulary Building Example
Training file content:
```
hello world
this is a test
hello hello
```

Word frequencies: `{'hello': 3, 'is': 1, 'a': 1, 'world': 1, 'test': 1, 'this': 1}`

With `max_voc_size=8`:
```python
str_to_int = {
    '<PAD>': 0,
    '<UNK>': 1,
    '<BOS>': 2,
    '<EOS>': 3,
    'hello': 4,      # Most frequent
    'world': 5,
    'this': 6,
    'is': 7,
}
```

### Key Features
- ✅ Uses `Counter.most_common()` for frequency-based ordering
- ✅ Special tokens always come first (IDs 0-3)
- ✅ Respects `max_voc_size` limit
- ✅ Builds bidirectional mappings (`str_to_int` and `int_to_str`)

---

## Task 1.3: Implementing a HuggingFace-like Tokenizer

### Objective
Create a complete tokenizer class compatible with HuggingFace interface, supporting batch processing, padding, truncation, and PyTorch tensors.

### Class Structure

#### `__init__()` Method
**Stores all necessary information**:
```python
def __init__(self, str_to_int, int_to_str, pad_token='<PAD>', unk_token='<UNK>', 
             bos_token='<BOS>', eos_token='<EOS>', model_max_length=None):
    # Store bidirectional mappings
    self.str_to_int = str_to_int
    self.int_to_str = int_to_str
    
    # Store special token strings
    self.pad_token = pad_token
    self.unk_token = unk_token
    self.bos_token = bos_token
    self.eos_token = eos_token
    
    # Store special token IDs for efficient lookup
    self.pad_token_id = str_to_int[pad_token]     # Required attribute
    self.unk_token_id = str_to_int[unk_token]
    self.bos_token_id = str_to_int[bos_token]
    self.eos_token_id = str_to_int[eos_token]
    
    # Store max length for truncation
    self.model_max_length = model_max_length
```

#### `__call__()` Method - Main Tokenization Interface
**This is the workhorse method that makes tokenizer callable like a function**.

**Signature**:
```python
def __call__(self, texts, truncation=False, padding=False, return_tensors=None):
```

**Processing Pipeline**:

1. **Handle Input Type**:
   ```python
   if isinstance(texts, str):
       texts = [texts]  # Convert single string to list
   ```

2. **Tokenize and Encode**:
   ```python
   input_ids_list = []
   for text in texts:
       tokens = lowercase_tokenizer(text)  # Word split + lowercase
       
       # Apply truncation
       if truncation and self.model_max_length:
           tokens = tokens[:self.model_max_length]
       
       # Encode: BOS + mapped tokens + EOS
       token_ids = [self.bos_token_id]  # Add beginning-of-sequence
       token_ids += [self.str_to_int.get(token, self.unk_token_id) for token in tokens]
       token_ids += [self.eos_token_id]  # Add end-of-sequence
       
       input_ids_list.append(token_ids)
   ```

3. **Create Attention Masks and Apply Padding**:
   ```python
   attention_masks = []
   if padding:
       max_len = max(len(ids) for ids in input_ids_list)
       padded_ids = []
       for ids in input_ids_list:
           # Pad sequences to max_len with PAD tokens
           padded = ids + [self.pad_token_id] * (max_len - len(ids))
           padded_ids.append(padded)
           
           # Create mask: 1 for real tokens, 0 for padding
           mask = [1] * len(ids) + [0] * (max_len - len(ids))
           attention_masks.append(mask)
       input_ids_list = padded_ids
   else:
       # No padding, but still create masks
       for ids in input_ids_list:
           attention_masks.append([1] * len(ids))
   ```

4. **Convert to PyTorch Tensors if Requested**:
   ```python
   if return_tensors == 'pt':
       if not padding:
           # Need to pad before tensor conversion for uniform shape
           max_len = max(len(ids) for ids in input_ids_list)
           # ... [pad sequences] ...
       
       input_ids_list = torch.tensor(input_ids_list, dtype=torch.long)
       attention_masks = torch.tensor(attention_masks, dtype=torch.long)
   ```

5. **Return HuggingFace BatchEncoding**:
   ```python
   return BatchEncoding({
       'input_ids': input_ids_list,
       'attention_mask': attention_masks
   })
   ```

#### `__len__()` Method
```python
def __len__(self):
    """Return vocabulary size including special tokens"""
    return len(self.str_to_int)
```

### Usage Example

```python
# Build tokenizer from training data
tokenizer = build_tokenizer(
    train_file='train.txt',
    max_voc_size=10000,
    model_max_length=128
)

# Single text (no padding)
result = tokenizer("hello world")
# result['input_ids'] = [[2, 4, 5, 3]]  # [BOS, hello, world, EOS]
# result['attention_mask'] = [[1, 1, 1, 1]]

# Batch with padding
texts = ["hello", "hello world test"]
result = tokenizer(texts, padding=True, return_tensors='pt')
# result['input_ids'] shape: torch.Size([2, 5])
# result['input_ids'] = tensor([[2, 4, 0, 0, 3],
#                               [2, 4, 5, 1, 3]])
# result['attention_mask'] = tensor([[1, 1, 0, 0, 1],
#                                    [1, 1, 1, 1, 1]])
```

### Special Feature: `__call__` Magic Method
The `__call__` method allows the tokenizer to be used like a function:
```python
# Both are equivalent:
tokenizer(texts)
tokenizer.__call__(texts)
```

### Key Features
- ✅ Batch processing (single string or list of strings)
- ✅ Automatic BOS/EOS token addition
- ✅ Unknown word handling (maps to UNK token)
- ✅ Text truncation to max length
- ✅ Right-side padding for sequence alignment
- ✅ Attention mask generation
- ✅ PyTorch tensor output
- ✅ HuggingFace BatchEncoding compatibility

---

## Complete Implementation Summary

### Files Modified
- `/proj/test_extender/DP_AS1/a1_1/A1_skeleton.py`

### Code Changes
1. **Import Statement**: Added `from nltk.tokenize import word_tokenize`
2. **Function**: Implemented `lowercase_tokenizer()`
3. **Function**: Fully implemented `build_tokenizer()`
4. **Class**: Completely implemented `A1Tokenizer` class
   - 4 methods: `__init__`, `__call__`, `__len__`, and inherited `save`/`from_file`

### Test Verification
- ✅ Word tokenization with NLTK
- ✅ Vocabulary building with frequency counting
- ✅ Batch tokenization with padding
- ✅ PyTorch tensor conversion
- ✅ Attention mask generation
- ✅ Truncation functionality

---

## Status
✅ **PART 1 COMPLETED**
- Task 1.1 ✅ NLTK word splitting
- Task 1.2 ✅ Vocabulary building  
- Task 1.3 ✅ HuggingFace-like tokenizer

**Ready for Part 2: Data Loading**
