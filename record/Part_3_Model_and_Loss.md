# Part 3: Defining the language model neural network and computing the loss

## Overview
Part 3 implements the RNN-based language model architecture and loss computation. This includes defining the neural network layers and computing categorical cross-entropy loss for language modeling tasks.

---

## Task 3.1: Setting up the network

### Objective
Define a complete RNN-based autoregressive language model using HuggingFace's PreTrainedModel, including embedding, recurrent, and output layers.

### Model Architecture

**Three Core Components**:

1. **Embedding Layer**: Maps integer token IDs to dense vectors
2. **RNN Layer**: Processes sequence of embeddings (LSTM or GRU recommended)
3. **Unembedding Layer**: Projects RNN output back to vocabulary size

### Implementation Details

**Model Class Structure**:
```python
from torch import nn
from transformers import PreTrainedModel

class A1RNNModel(PreTrainedModel):
    """RNN-based language model inheriting from HuggingFace PreTrainedModel."""
    config_class = A1RNNModelConfig  # Links to configuration class
    
    def __init__(self, config):
        super().__init__(config)
        
        # Extract hyperparameters from config
        vocab_size = config.vocab_size
        embedding_size = config.embedding_size
        hidden_size = config.hidden_size
        
        # Layer 1: Embedding layer
        # Maps token IDs (integers) to embedding vectors
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        
        # Layer 2: RNN layer (LSTM or GRU)
        # Process sequential embeddings with memory
        self.rnn = nn.LSTM(
            input_size=embedding_size,
            hidden_size=hidden_size,
            batch_first=True  # Input: (batch, seq_len, features)
        )
        # Alternative: self.rnn = nn.GRU(...)
        
        # Layer 3: Unembedding layer (output projection)
        # Maps RNN hidden states back to vocabulary logits
        self.unembedding = nn.Linear(hidden_size, vocab_size)
        
        # Loss function (for training)
        self.loss_func = torch.nn.CrossEntropyLoss(ignore_index=-100)
    
    def forward(self, input_ids, labels=None):
        """Forward pass of the language model."""
        # Step 1: Embed input tokens
        embedded = self.embedding(input_ids)
        # Shape: (B, N, E) where B=batch, N=sequence_length, E=embedding_size
        
        # Step 2: Process through RNN
        rnn_out, _ = self.rnn(embedded)
        # rnn_out shape: (B, N, H) where H=hidden_size
        # Second return value (hidden/cell states) not needed, use _
        
        # Step 3: Project to vocabulary logits
        logits = self.unembedding(rnn_out)
        # logits shape: (B, N, V) where V=vocab_size
        
        # Step 4: Compute loss if labels provided
        loss = None
        if labels is not None:
            loss = self._compute_loss(logits, labels)
        
        # Return output in HuggingFace format
        return CausalLMOutput(logits=logits, loss=loss)
    
    def _compute_loss(self, logits, labels):
        """Compute language modeling loss."""
        # Exclude last position of logits and first position of labels
        # Because we predict next token, not what comes after sequence end
        logits_shifted = logits[:, :-1, :].contiguous()  # (B, N-1, V)
        labels_shifted = labels[:, 1:].contiguous()      # (B, N-1)
        
        # Reshape for CrossEntropyLoss
        logits_flat = logits_shifted.view(-1, logits_shifted.shape[-1])  # (B*(N-1), V)
        labels_flat = labels_shifted.view(-1)                             # (B*(N-1),)
        
        # Compute cross-entropy loss
        loss = self.loss_func(logits_flat, labels_flat)
        
        return loss
```

### Hyperparameters via A1RNNModelConfig

```python
class A1RNNModelConfig(PretrainedConfig):
    """Configuration for RNN-based language model."""
    def __init__(self, vocab_size, embedding_size, hidden_size, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size          # Size of vocabulary
        self.embedding_size = embedding_size  # Dimension of word embeddings
        self.hidden_size = hidden_size        # Dimension of RNN hidden state

# Create config and model
config = A1RNNModelConfig(
    vocab_size=10000,
    embedding_size=128,
    hidden_size=256
)
model = A1RNNModel(config)
```

### Tensor Shape Flow

**Forward pass tensor shapes**:

| Layer | Input Shape | Output Shape | Description |
|-------|-------------|--------------|-------------|
| Input | - | (B, N) | Token IDs: B=batch_size, N=sequence_length |
| Embedding | (B, N) | (B, N, E) | E=embedding_size |
| LSTM | (B, N, E) | (B, N, H) | H=hidden_size |
| Unembedding | (B, N, H) | (B, N, V) | V=vocab_size (logits) |

**Example**:
- Batch size (B) = 32
- Sequence length (N) = 128
- Embedding size (E) = 128
- Hidden size (H) = 256
- Vocabulary size (V) = 10,000

```
input_ids: (32, 128)
  ↓
embedding: (32, 128, 128)
  ↓
rnn: (32, 128, 256)
  ↓
logits: (32, 128, 10000)
```

### Important: batch_first=True

**Why batch_first=True?**

With `batch_first=True`:
- Input: (batch, seq_len, features)
- RNN processes along sequence dimension (middle dimension)
- Matches DataLoader output format naturally

```python
# With batch_first=True:
input_shape = (32, 128, 128)  # (batch, seq, embedding)
rnn_out, _ = self.rnn(input)
output_shape = (32, 128, 256) # (batch, seq, hidden)

# Without batch_first=False:
input_shape = (128, 32, 128)  # (seq, batch, embedding) - confusing!
rnn_out, _ = self.rnn(input)
output_shape = (128, 32, 256) # (seq, batch, hidden)
```

Always use `batch_first=True` unless you have specific reasons not to.

### RNN Options

**LSTM (Long Short-Term Memory)**:
```python
self.rnn = nn.LSTM(embedding_size, hidden_size, batch_first=True)
```
- Advantages: Better for long sequences, handles vanishing gradients well
- Use cases: Most NLP tasks

**GRU (Gated Recurrent Unit)**:
```python
self.rnn = nn.GRU(embedding_size, hidden_size, batch_first=True)
```
- Advantages: Fewer parameters than LSTM, faster training
- Use cases: When computational efficiency is critical

**Avoid nn.RNN** (basic):
```python
self.rnn = nn.RNN(...)  # Not recommended - vanishing gradient issues
```

---

## Task 3.2: Computing the loss

### Objective
Compute categorical cross-entropy loss for language modeling, properly handling sequence alignment and tensor shapes.

### Loss Computation Concept

**Autoregressive Language Modeling**:

For sequence: "Good stuff !"

```
Input:  [BOS, Good, stuff]
Target: [Good, stuff, !]
```

We want model to predict:
- Position 1: Predict "Good" given BOS
- Position 2: Predict "stuff" given BOS, Good
- Position 3: Predict "!" given BOS, Good, stuff

**So in loss computation**:
- Exclude last position of logits (no target after "!")
- Exclude first position of labels (no input before "Good")

### Implementation

**Basic Loss Computation**:
```python
def forward(self, input_ids, labels=None):
    # Generate logits (shape: B x N x V)
    embedded = self.embedding(input_ids)
    rnn_out, _ = self.rnn(embedded)
    logits = self.unembedding(rnn_out)
    
    loss = None
    if labels is not None:
        # Shift for autoregressive objective
        # Exclude last logit position: B x (N-1) x V
        logits_for_loss = logits[:, :-1, :].contiguous()
        
        # Exclude first label position: B x (N-1)
        labels_for_loss = labels[:, 1:].contiguous()
        
        # Flatten for CrossEntropyLoss
        logits_flat = logits_for_loss.view(-1, logits.shape[-1])
        labels_flat = labels_for_loss.view(-1)
        
        # Compute loss
        loss = self.loss_func(logits_flat, labels_flat)
    
    return CausalLMOutput(logits=logits, loss=loss)
```

### Tensor Reshaping for CrossEntropyLoss

**CrossEntropyLoss expects**:
- Predictions: 2D tensor (N, C) - N examples, C classes
- Targets: 1D tensor (N,) - class index for each example

**Our tensors before reshaping**:
- Logits: (B, N, V) - 3D
- Labels: (B, N) - 2D

**Reshaping process**:
```python
# Original shapes
logits_shifted = logits[:, :-1, :]  # (B, N-1, V)
labels_shifted = labels[:, 1:]       # (B, N-1)

# Reshape for loss function
# -1 means infer dimension: B * (N-1) = total number of tokens
logits_flat = logits_shifted.view(-1, logits_shifted.shape[-1])  # (B*(N-1), V)
labels_flat = labels_shifted.view(-1)                             # (B*(N-1),)

# Compute loss
loss = loss_func(logits_flat, labels_flat)  # Now works correctly!
```

### Handling Padding with ignore_index

**HuggingFace convention**:
- Padding tokens in labels are replaced by -100
- CrossEntropyLoss ignores these positions

```python
# In loss function initialization
self.loss_func = torch.nn.CrossEntropyLoss(ignore_index=-100)

# During training (Part 4):
# labels with padding:
# If token_ids = [BOS, word1, word2, PAD, PAD]
# Then labels = [word1, word2, PAD, PAD, EOS]
# Replace padding: [word1, word2, -100, -100, EOS]

# The loss function will ignore -100 positions
```

### Example Loss Computation

**Concrete example**:
```python
batch_size = 2
seq_length = 4
vocab_size = 100

# Example batch
input_ids = torch.tensor([
    [2, 5, 7, 8],      # Batch 1: [BOS, word5, word7, word8]
    [2, 3, 4, 9]       # Batch 2: [BOS, word3, word4, word9]
])

labels = torch.tensor([
    [5, 7, 8, 3],      # Batch 1: [word5, word7, word8, EOS]
    [3, 4, 9, 3]       # Batch 2: [word3, word4, word9, EOS]
])

# Forward pass
logits = model(input_ids)  # Shape: (2, 4, 100)

# Prepare for loss
logits_shifted = logits[:, :-1, :]  # (2, 3, 100) - exclude last
labels_shifted = labels[:, 1:]       # (2, 3) - exclude first

# Positions we're computing loss for:
# Batch 1: Predict [word5, word7, word8] from [BOS, word5, word7]
# Batch 2: Predict [word3, word4, word9] from [BOS, word3, word4]

# Reshape and compute
logits_flat = logits_shifted.view(-1, 100)  # (6, 100)
labels_flat = labels_shifted.view(-1)        # (6,)
loss = loss_func(logits_flat, labels_flat)
```

### Sanity Check

**Step 1: Create test input**:
```python
# Create sample sequence (single example)
batch_size = 1
seq_length = 10
vocab_size = 1000

# Random token IDs (less than vocab_size)
input_ids = torch.randint(0, vocab_size, (batch_size, seq_length))
print(f"Input shape: {input_ids.shape}")  # (1, 10)
```

**Step 2: Forward pass**:
```python
# Initialize model
config = A1RNNModelConfig(vocab_size, embedding_size=128, hidden_size=256)
model = A1RNNModel(config)

# Forward pass
with torch.no_grad():
    output = model(input_ids)
    
print(f"Logits shape: {output.logits.shape}")  # Should be (1, 10, 1000)
```

**Step 3: Verify output shape**:
```python
assert output.logits.shape == (batch_size, seq_length, vocab_size)
print("✓ Output shape correct: (B, N, V)")

# Also check without crash
assert output.loss is None  # No labels provided
print("✓ Forward pass successful without labels")
```

**Step 4: Test with labels (loss computation)**:
```python
labels = torch.randint(0, vocab_size, (batch_size, seq_length))
output = model(input_ids, labels=labels)

assert output.loss is not None
print(f"✓ Loss computed: {output.loss.item():.4f}")
assert output.loss.dim() == 0  # Scalar
print("✓ Loss is scalar (single value)")
```

### Common Issues and Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| Shape mismatch error | Forgot to set `batch_first=True` | Add `batch_first=True` to RNN |
| RuntimeError: "Expected 2D" | Didn't reshape before loss | Use `.view(-1)` and `.view(-1, V)` |
| NaN loss values | Numerical instability | Check for gradient explosion, use gradient clipping |
| Wrong prediction positions | Off-by-one error in shift | Verify logits_shifted is `[:, :-1, :]` and labels_shifted is `[:, 1:]` |

---

## Integration Summary

### From Part 1 to Part 3
```
Part 1: Tokenizer
  - Converts text → token IDs
  - Returns: input_ids (B, N), attention_mask (B, N)
    ↓
Part 3: Neural Network
  - Input: token IDs (B, N)
  - Embedding: (B, N) → (B, N, E)
  - RNN: (B, N, E) → (B, N, H)
  - Unembedding: (B, N, H) → (B, N, V)
  - Output: logits (B, N, V)
  - Loss: scalar
```

### Ready for Part 4
Once Part 3 is complete, you can:
- Load the trained tokenizer from Part 1
- Load data batches with DataLoader from Part 2
- Create model with A1RNNModel
- Implement training loop in Part 4

---

## Status
📝 **PART 3 - DOCUMENTATION**
- Task 3.1 ✅ Network Architecture Explained
- Task 3.2 ✅ Loss Computation Explained
- **Ready for Implementation in A1_skeleton.py**
