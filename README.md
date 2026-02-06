# Decoder-Only Transformer for Language Modeling

A compact, educational implementation of decoder-only Transformers for language modeling in PyTorch. The project contains two notebooks:
- A character-level Transformer trained on Tiny Shakespeare (GPTModel01.ipynb).
- A GPT-style, token-level Transformer with a minimal training loop and sampling (train_gpt2.ipynb).

This repository is intended for learning and experimentation rather than production training.

## Contents

- GPTModel01.ipynb: Character-level Transformer with multi-head self-attention, feed-forward blocks, training loop, and text generation.
- train_gpt2.ipynb: GPT-style decoder-only Transformer using GPT-2 BPE tokenization (tiktoken), plus a simple DataLoader and short training loop.
- input.txt: Tiny Shakespeare corpus used for training.

## Model Overview

### GPTModel01 (character-level)
- Tokenization: character-level (unique characters in input.txt).
- Embeddings: token and positional embeddings.
- Blocks: repeated Transformer blocks (multi-head attention + feed-forward) with residual connections and layer norm.
- Objective: next-character prediction with cross-entropy loss.
- Generation: autoregressive sampling from the model.

Key hyperparameters defined in the notebook:
- batch_size = 64
- block_size = 256
- n_embd = 384
- n_head = 6
- n_layer = 6
- dropout = 0.2

### train_gpt2 (token-level)
- Tokenization: GPT-2 BPE via tiktoken.
- Embeddings: token and positional embeddings.
- Blocks: GPT-style attention + MLP with residuals and layer norm.
- Weight tying between token embeddings and lm head.
- Simple DataLoader that streams tokens from input.txt.

## Requirements

- Python 3.9+
- PyTorch (GPU optional but recommended)
- tiktoken (for train_gpt2.ipynb)
- tqdm (for GPTModel01.ipynb)

Install dependencies (recommended):

```bash
pip install torch tiktoken tqdm
```

Optional (only if experimenting with the extra cells in train_gpt2.ipynb):

```bash
pip install triton
```

## How to Run

1. Open the repository folder in VS Code.
2. Open the notebook you want to run.
3. Run cells top to bottom.

### GPTModel01.ipynb
- Loads input.txt, builds a character vocabulary, trains a small decoder-only Transformer, and generates text.
- The final cell generates samples and writes a longer sample to more.txt.

### train_gpt2.ipynb
- Builds a GPT-style model and a minimal training loop on tokenized input.txt.
- Uses tiktoken for GPT-2 tokenization and can generate short sequences.

Note: Some cells in train_gpt2.ipynb use sys.exit() to stop execution early. Comment those lines if you want to continue running subsequent cells.

## Data

input.txt is the Tiny Shakespeare corpus. It is used as the training data for both notebooks.

## Project Structure

```
.
├── GPTModel01.ipynb
├── train_gpt2.ipynb
└── input.txt
```

## Notes and Tips

- GPU usage: Both notebooks detect CUDA if available. For CPU-only runs, reduce batch size and block size if you run out of memory.
- Reproducibility: The notebooks set seeds for PyTorch, but results may still vary across devices.
- Experimentation: You can adjust n_layer, n_head, n_embd, and block_size to explore tradeoffs in model size and quality.

## License

No license file is currently included. Add one if you plan to redistribute or reuse the code.
