
import torch, nltk, pickle
from nltk.tokenize import word_tokenize
from torch import nn
from collections import Counter
from transformers import BatchEncoding, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from torch.utils.data import DataLoader
import numpy as np
import sys, time, os

###
### Part 1. Tokenization.
###
def lowercase_tokenizer(text):
    return [t.lower() for t in word_tokenize(text)]

def build_tokenizer(train_file, tokenize_fun=lowercase_tokenizer, max_voc_size=None, model_max_length=None,
                    pad_token='<PAD>', unk_token='<UNK>', bos_token='<BOS>', eos_token='<EOS>'):
    """ Build a tokenizer from the given file.

        Args:
             train_file:        The name of the file containing the training texts.
             tokenize_fun:      The function that maps a text to a list of string tokens.
             max_voc_size:      The maximally allowed size of the vocabulary.
             model_max_length:  Truncate texts longer than this length.
             pad_token:         The dummy string corresponding to padding.
             unk_token:         The dummy string corresponding to out-of-vocabulary tokens.
             bos_token:         The dummy string corresponding to the beginning of the text.
             eos_token:         The dummy string corresponding to the end the text.
    """

    # Count word frequencies from training file
    word_freq = Counter()
    with open(train_file, 'r', encoding='utf-8') as f:
        for line in f:
            tokens = tokenize_fun(line.strip())
            word_freq.update(tokens)
    
    # Initialize vocabulary with special tokens
    str_to_int = {}
    str_to_int[pad_token] = len(str_to_int)
    str_to_int[unk_token] = len(str_to_int)
    str_to_int[bos_token] = len(str_to_int)
    str_to_int[eos_token] = len(str_to_int)
    
    # Add words sorted by frequency, respecting max_voc_size
    if max_voc_size:
        most_common = word_freq.most_common(max_voc_size - len(str_to_int))
    else:
        most_common = word_freq.most_common()
    
    for word, freq in most_common:
        str_to_int[word] = len(str_to_int)
    
    # Build reverse mapping (int to str)
    int_to_str = {v: k for k, v in str_to_int.items()}
    
    return A1Tokenizer(str_to_int=str_to_int, int_to_str=int_to_str, pad_token=pad_token, 
                       unk_token=unk_token, bos_token=bos_token, eos_token=eos_token, 
                       model_max_length=model_max_length)

class A1Tokenizer:
    """A minimal implementation of a tokenizer similar to tokenizers in the HuggingFace library."""

    def __init__(self, str_to_int, int_to_str, pad_token='<PAD>', unk_token='<UNK>', 
                 bos_token='<BOS>', eos_token='<EOS>', model_max_length=None):
        # Store bidirectional mappings
        self.str_to_int = str_to_int
        self.int_to_str = int_to_str
        
        # Store special tokens
        self.pad_token = pad_token
        self.unk_token = unk_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        
        # Store special token IDs for efficient access
        self.pad_token_id = str_to_int[pad_token]     # Compulsory attribute.
        self.unk_token_id = str_to_int[unk_token]
        self.bos_token_id = str_to_int[bos_token]
        self.eos_token_id = str_to_int[eos_token]
        
        self.model_max_length = model_max_length # Needed for truncation.

    def __call__(self, texts, truncation=False, padding=False, return_tensors=None):
        """Tokenize the given texts and return a BatchEncoding containing the integer-encoded tokens.
           
           Args:
             texts:           The texts to tokenize.
             truncation:      Whether the texts should be truncated to model_max_length.
             padding:         Whether the tokenized texts should be padded on the right side.
             return_tensors:  If None, then return lists; if 'pt', then return PyTorch tensors.

           Returns:
             A BatchEncoding where the field `input_ids` stores the integer-encoded texts.
        """
        if return_tensors and return_tensors != 'pt':
            raise ValueError('Should be pt')
        
        # TODO: Your work here is to split the texts into words and map them to integer values.
        # 
        # - If `truncation` is set to True, the length of the encoded sequences should be 
        #   at most self.model_max_length.
        # - If `padding` is set to True, then all the integer-encoded sequences should be of the
        #   same length. That is: the shorter sequences should be "padded" by adding dummy padding
        #   tokens on the right side.
        # - If `return_tensors` is undefined, then the returned `input_ids` should be a list of lists.
        #   Otherwise, if `return_tensors` is 'pt', then `input_ids` should be a PyTorch 2D tensor.

        # TODO: Return a BatchEncoding where input_ids stores the result of the integer encoding.
        # Optionally, if you want to be 100% HuggingFace-compatible, you should also include an 
        # attention mask of the same shape as input_ids. In this mask, padding tokens correspond
        # to the the value 0 and real tokens to the value 1.
        
        # Convert single string to list
        if isinstance(texts, str):
            texts = [texts]
        
        # Tokenize and encode each text to integer IDs
        input_ids_list = []
        for text in texts:
            # Tokenize with lowercase_tokenizer
            tokens = lowercase_tokenizer(text)
            
            # Truncate to max length if needed
            if truncation and self.model_max_length:
                tokens = tokens[:self.model_max_length]
            
            # Encode: add BOS, map tokens to IDs (unknown->UNK), add EOS
            token_ids = [self.bos_token_id] + [self.str_to_int.get(token, self.unk_token_id) for token in tokens] + [self.eos_token_id]
            input_ids_list.append(token_ids)
        
        # Apply padding and create attention masks
        attention_masks = []
        if padding:
            # Pad all sequences to max length
            max_len = max(len(ids) for ids in input_ids_list) if input_ids_list else 0
            padded_ids = []
            for ids in input_ids_list:
                padded = ids + [self.pad_token_id] * (max_len - len(ids))
                padded_ids.append(padded)
                # Attention mask: 1 for real tokens, 0 for padding
                mask = [1] * len(ids) + [0] * (max_len - len(ids))
                attention_masks.append(mask)
            input_ids_list = padded_ids
        else:
            # Create attention masks without padding
            for ids in input_ids_list:
                attention_masks.append([1] * len(ids))
        
        # Convert to PyTorch tensors if requested
        if return_tensors == 'pt':
            # Ensure uniform shape for tensor by padding if needed
            if not padding:
                max_len = max(len(ids) for ids in input_ids_list) if input_ids_list else 0
                padded_ids = []
                new_masks = []
                for ids, mask in zip(input_ids_list, attention_masks):
                    padded = ids + [self.pad_token_id] * (max_len - len(ids))
                    padded_ids.append(padded)
                    new_mask = mask + [0] * (max_len - len(ids))
                    new_masks.append(new_mask)
                input_ids_list = padded_ids
                attention_masks = new_masks
            
            # Convert to tensors
            input_ids_list = torch.tensor(input_ids_list, dtype=torch.long)
            attention_masks = torch.tensor(attention_masks, dtype=torch.long)
        
        return BatchEncoding({
            'input_ids': input_ids_list,
            'attention_mask': attention_masks
        })

    def __len__(self):
        """Return the size of the vocabulary."""
        # Return total vocabulary size (including special tokens)
        return len(self.str_to_int)
    
    def save(self, filename):
        """Save the tokenizer to the given file."""
        with open(filename, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def from_file(filename):
        """Load a tokenizer from the given file."""
        with open(filename, 'rb') as f:
            return pickle.load(f)
   

###
### Part 3. Defining the model.
###

class A1RNNModelConfig(PretrainedConfig):
    """Configuration object that stores hyperparameters that define the RNN-based language model."""
    def __init__(self, vocab_size=5000, embedding_size=128, hidden_size=256, **kwargs):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.embedding_size = embedding_size

class A1RNNModel(PreTrainedModel):
    """The neural network model that implements a RNN-based language model."""
    config_class = A1RNNModelConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Task 3.1: Set up the three network layers
        # Layer 1: Embedding layer - maps token IDs to dense vectors
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_size)
        
        # Layer 2: RNN layer - processes sequence of embeddings (LSTM recommended)
        # Use batch_first=True so input is (batch, seq_len, features)
        self.rnn = nn.LSTM(config.embedding_size, config.hidden_size, batch_first=True)
        
        # Layer 3: Unembedding layer - projects RNN output back to vocabulary logits
        self.unembedding = nn.Linear(config.hidden_size, config.vocab_size)

        # Note: -100 is the value HuggingFace conventionally uses to refer to tokens
        # where we do not want to compute the loss.
        self.loss_func = torch.nn.CrossEntropyLoss(ignore_index=-100)


    def forward(self, input_ids, labels=None):
        """The forward pass of the RNN-based language model.
        
           Args:
             - input_ids:  The input tensor (2D), consisting of a batch of integer-encoded texts.
             - labels:     The reference tensor (2D), consisting of a batch of integer-encoded texts.
           Returns:
             A CausalLMOutput containing
               - logits:   The output tensor (3D), consisting of logits for all token positions for all vocabulary items.
               - loss:     The loss computed on this batch.               
        """
        # Task 3.1: Apply the three network layers for forward pass
        # Step 1: Embed input tokens - (B, N) -> (B, N, E)
        embedded = self.embedding(input_ids)
        
        # Step 2: Process through RNN - (B, N, E) -> (B, N, H)
        # LSTM returns (output, (hidden_state, cell_state)), we only need the output
        rnn_out, _ = self.rnn(embedded)
        
        # Step 3: Project to vocabulary logits - (B, N, H) -> (B, N, V)
        logits = self.unembedding(rnn_out)
        
        # Task 3.2: Compute loss if labels provided
        loss = None
        if labels is not None:
            # Exclude last position of logits and first position of labels
            # This is because we predict next token: predict token[i] from token[i-1]
            logits_shifted = logits[:, :-1, :].contiguous()  # (B, N-1, V)
            labels_shifted = labels[:, 1:].contiguous()      # (B, N-1)
            
            # Reshape for CrossEntropyLoss - requires 2D logits (N, C) and 1D labels (N,)
            logits_flat = logits_shifted.view(-1, logits_shifted.shape[-1])  # (B*(N-1), V)
            labels_flat = labels_shifted.view(-1)                             # (B*(N-1),)
            
            # Compute cross-entropy loss (ignore_index=-100 ignores padding tokens)
            loss = self.loss_func(logits_flat, labels_flat)

        return CausalLMOutput(logits=logits, loss=loss)


###
### Part 4. Training the language model.
###

## Hint: the following TrainingArguments hyperparameters may be relevant for your implementation:
#
# - optim:            What optimizer to use. You can assume that this is set to 'adamw_torch',
#                     meaning that we use the PyTorch AdamW optimizer.
# - eval_strategy:    You can assume that this is set to 'epoch', meaning that the model should
#                     be evaluated on the validation set after each epoch
# - use_cpu:          Force the trainer to use the CPU; otherwise, CUDA or MPS should be used.
#                     (In your code, you can just use the provided method select_device.)
# - learning_rate:    The optimizer's learning rate.
# - num_train_epochs: The number of epochs to use in the training loop.
# - per_device_train_batch_size: 
#                     The batch size to use while training.
# - per_device_eval_batch_size:
#                     The batch size to use while evaluating.
# - output_dir:       The directory where the trained model will be saved.

class A1Trainer:
    """A minimal implementation similar to a Trainer from the HuggingFace library."""

    def __init__(self, model, args, train_dataset, eval_dataset, tokenizer):
        """Set up the trainer.
           
           Args:
             model:          The model to train.
             args:           The training parameters stored in a TrainingArguments object.
             train_dataset:  The dataset containing the training documents.
             eval_dataset:   The dataset containing the validation documents.
             eval_dataset:   The dataset containing the validation documents.
             tokenizer:      The tokenizer.
        """
        self.model = model
        self.args = args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer

        assert(args.optim == 'adamw_torch')
        assert(args.eval_strategy == 'epoch')

    def select_device(self):
        """Return the device to use for training, depending on the training arguments and the available backends."""
        if self.args.use_cpu:
            return torch.device('cpu')
        if not self.args.no_cuda and torch.cuda.is_available():
            return torch.device('cuda')
        if torch.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
            
    def train(self):
        """Train the model."""
        args = self.args

        device = self.select_device()
        print('Device:', device)
        self.model.to(device)
        
        # Task 4.1: Set up optimizer (AdamW with learning rate from args)
        # Note: loss computation is handled by the model (uses -100 for padding tokens per HuggingFace convention)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=args.learning_rate)

        # Task 4.1: Set up DataLoaders with appropriate batch sizes
        train_loader = DataLoader(self.train_dataset, batch_size=args.per_device_train_batch_size, shuffle=True)
        val_loader = DataLoader(self.eval_dataset, batch_size=args.per_device_eval_batch_size, shuffle=False)
        
        # Task 4.1: Training loop implementation
        print(f"\nStarting training for {args.num_train_epochs} epochs...")
        
        for epoch in range(args.num_train_epochs):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{args.num_train_epochs}")
            print(f"{'='*60}")
            
            # TRAINING PHASE
            self.model.train()
            total_train_loss = 0.0
            num_train_batches = 0
            
            for batch_idx, batch_texts in enumerate(train_loader):
                # Convert batch to list format
                if isinstance(batch_texts, (list, tuple)):
                    batch_texts = list(batch_texts)
                else:
                    batch_texts = [batch_texts]
                
                # PREPROCESSING: Tokenize batch with truncation and padding
                tokenized = self.tokenizer(batch_texts, truncation=True, padding=True, return_tensors='pt')
                input_ids = tokenized['input_ids'].to(device)
                
                # Create labels: copy of input_ids with padding tokens replaced by -100
                # This tells the loss function to ignore padding positions
                labels = input_ids.clone()
                labels[labels == self.tokenizer.pad_token_id] = -100
                
                # FORWARD PASS: Get model predictions and loss
                outputs = self.model(input_ids, labels=labels)
                loss = outputs.loss
                
                # BACKWARD PASS AND OPTIMIZATION
                optimizer.zero_grad()           # Clear previous gradients
                loss.backward()                 # Compute gradients
                optimizer.step()                # Update model parameters
                
                # Accumulate loss for monitoring
                total_train_loss += loss.item()
                num_train_batches += 1
                
                # Print progress every 10 batches
                if (batch_idx + 1) % 10 == 0:
                    current_loss = total_train_loss / num_train_batches
                    print(f"  Batch {batch_idx + 1}: Loss = {current_loss:.6f}")
            
            # Calculate average training loss for epoch
            avg_train_loss = total_train_loss / num_train_batches
            print(f"Training Loss: {avg_train_loss:.6f}")
            
            # VALIDATION PHASE (after each epoch as specified by eval_strategy)
            if args.eval_strategy == 'epoch':
                self.model.eval()  # Set model to evaluation mode
                total_val_loss = 0.0
                num_val_batches = 0
                
                with torch.no_grad():  # Disable gradient computation for faster evaluation
                    for batch_texts in val_loader:
                        # Convert batch to list format
                        if isinstance(batch_texts, (list, tuple)):
                            batch_texts = list(batch_texts)
                        else:
                            batch_texts = [batch_texts]
                        
                        # Tokenize batch
                        tokenized = self.tokenizer(batch_texts, truncation=True, padding=True, return_tensors='pt')
                        input_ids = tokenized['input_ids'].to(device)
                        
                        # Create labels with padding replaced by -100
                        labels = input_ids.clone()
                        labels[labels == self.tokenizer.pad_token_id] = -100
                        
                        # Forward pass (no gradient needed)
                        outputs = self.model(input_ids, labels=labels)
                        loss = outputs.loss
                        
                        total_val_loss += loss.item()
                        num_val_batches += 1
                
                avg_val_loss = total_val_loss / num_val_batches
                print(f"Validation Loss: {avg_val_loss:.6f}")

        print(f'\nTraining completed! Saving model to {args.output_dir}.')
        # FIX: Use pickle format instead of safetensors to preserve LSTM weights  
        self.model.save_pretrained(args.output_dir, safe_serialization=False)

    
