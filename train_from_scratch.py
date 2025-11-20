#!/usr/bin/env python3
"""
Train SmolLM2-135M from scratch with all speed optimizations
Matches the exact architecture of HuggingFaceTB/SmolLM2-135M

Features:
- Exact SmolLM2 architecture (30 layers, 576 hidden, GQA, RoPE)
- SmolLM2 tokenizer (GPT2TokenizerFast, 49,152 vocab)
- Random weight initialization (training from scratch)
- TF32 precision for Ampere GPUs
- BF16 mixed precision training (CUDA) or FP16 (MPS)
- Flash Attention (scaled_dot_product_attention)
- AdamW optimizer with cosine schedule
- Checkpoint saving every 500 epochs
- Training from input.txt
- **MPS (Apple Silicon) optimizations**
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import math
import os
import json
from pathlib import Path
from dataclasses import dataclass
import time
from tqdm import tqdm

# ============================================================================
# OPTIMIZATION 1: Enable TF32 for Ampere GPUs (CUDA only)
# ============================================================================
if torch.cuda.is_available():
    torch.set_float32_matmul_precision('high')

# ============================================================================
# MPS (Apple Silicon) Detection and Optimization
# ============================================================================
def get_device_config():
    """
    Intelligently select device and precision settings.

    Returns:
        device: torch device
        use_amp: whether to use automatic mixed precision
        amp_dtype: dtype for mixed precision (bfloat16 for CUDA, float16 for MPS)
        device_name: human-readable device name
    """
    if torch.cuda.is_available():
        return (
            torch.device("cuda"),
            True,
            torch.bfloat16,
            f"CUDA ({torch.cuda.get_device_name(0)})"
        )
    elif torch.backends.mps.is_available():
        return (
            torch.device("mps"),
            True,
            torch.float16,  # MPS works better with FP16 than BF16
            "Apple Silicon (MPS)"
        )
    else:
        return (
            torch.device("cpu"),
            False,
            torch.float32,
            "CPU"
        )

# ============================================================================
# Model Configuration (Matches SmolLM2-135M exactly)
# ============================================================================
@dataclass
class SmolLM2Config:
    # Core dimensions
    vocab_size: int = 49152
    hidden_size: int = 576
    intermediate_size: int = 1536
    num_hidden_layers: int = 30
    num_attention_heads: int = 9
    num_key_value_heads: int = 3  # Grouped Query Attention
    max_position_embeddings: int = 8192

    # Architecture details
    rms_norm_eps: float = 1e-5
    rope_theta: float = 100000.0
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0

    # Training
    initializer_range: float = 0.041666666666666664
    tie_word_embeddings: bool = True

    # Computed
    head_dim: int = None

    def __post_init__(self):
        self.head_dim = self.hidden_size // self.num_attention_heads


# ============================================================================
# RMS Normalization
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        # x: [batch, seq_len, hidden_size]
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


# ============================================================================
# Rotary Position Embeddings (RoPE)
# ============================================================================
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=8192, base=100000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Precompute frequencies
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, seq_len):
        # Generate position indices
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, :, :], emb.sin()[None, :, :]


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Apply rotary position embeddings to q and k"""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ============================================================================
# Grouped Query Attention with Flash Attention
# ============================================================================
class GroupedQueryAttention(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        # Projections
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta
        )

    def forward(self, hidden_states):
        batch_size, seq_len, _ = hidden_states.shape

        # Project to Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape for multi-head attention
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE
        cos, sin = self.rotary_emb(v, seq_len)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # Repeat KV heads for grouped query attention
        k = k.repeat_interleave(self.num_key_value_groups, dim=1)
        v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        # OPTIMIZATION: Flash Attention
        attn_output = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.config.attention_dropout if self.training else 0.0,
            is_causal=True
        )

        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output


# ============================================================================
# SwiGLU MLP
# ============================================================================
class MLP(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x):
        # SwiGLU: gate * up
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


# ============================================================================
# Transformer Decoder Layer
# ============================================================================
class DecoderLayer(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = MLP(config)

    def forward(self, hidden_states):
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states)
        hidden_states = residual + hidden_states

        # MLP with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


# ============================================================================
# SmolLM2 Model
# ============================================================================
class SmolLM2Model(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            DecoderLayer(config) for _ in range(config.num_hidden_layers)
        ])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids):
        # Embed tokens
        hidden_states = self.embed_tokens(input_ids)

        # Apply transformer layers
        for layer in self.layers:
            hidden_states = layer(hidden_states)

        # Final normalization
        hidden_states = self.norm(hidden_states)

        return hidden_states


# ============================================================================
# SmolLM2 for Causal LM (with tied embeddings)
# ============================================================================
class SmolLM2ForCausalLM(nn.Module):
    def __init__(self, config: SmolLM2Config):
        super().__init__()
        self.config = config
        self.model = SmolLM2Model(config)

        # LM head (will be tied to embeddings)
        if config.tie_word_embeddings:
            self.lm_head = None  # Will use embed_tokens.weight
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

    def forward(self, input_ids, labels=None):
        # Get hidden states from model
        hidden_states = self.model(input_ids)

        # Compute logits (using tied embeddings)
        if self.config.tie_word_embeddings:
            logits = F.linear(hidden_states, self.model.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden_states)

        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift for causal LM
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Compute cross-entropy loss
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100
            )

        return logits, loss

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())


# ============================================================================
# Dataset for input.txt with SmolLM2 Tokenizer (Sequential, Non-overlapping)
# ============================================================================
class TextDataset(Dataset):
    def __init__(self, file_path, tokenizer, block_size=1024, batch_size=4):
        self.block_size = block_size
        self.batch_size = batch_size
        self.tokenizer = tokenizer

        # Read input.txt
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Tokenize using SmolLM2 tokenizer
        print(f"Tokenizing text from {file_path}...")
        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

        # Calculate number of non-overlapping batches (like DataLoaderLite)
        tokens_per_batch = batch_size * block_size
        self.num_batches = len(self.data) // tokens_per_batch

        # Trim data to fit exactly into batches
        usable_tokens = self.num_batches * tokens_per_batch
        self.data = self.data[:usable_tokens]

        print(f"Dataset loaded from {file_path}")
        print(f"Total characters: {len(text):,}")
        print(f"Vocabulary size: {tokenizer.vocab_size}")
        print(f"Total tokens: {len(self.data):,}")
        print(f"Compression ratio: {len(text) / len(self.data):.2f} chars/token")
        print(f"Tokens per batch: {tokens_per_batch} ({batch_size} sequences × {block_size} tokens)")
        print(f"Number of batches: {self.num_batches:,}")

    def __len__(self):
        # Return number of non-overlapping batches
        return self.num_batches

    def __getitem__(self, idx):
        # Sequential non-overlapping batches
        # Each batch gets B*T consecutive tokens
        tokens_per_batch = self.batch_size * self.block_size
        start_idx = idx * tokens_per_batch

        # Get B*T+1 tokens (need +1 for target shift)
        chunk = self.data[start_idx:start_idx + tokens_per_batch + 1]

        # Ensure we have enough tokens (handle edge case)
        if len(chunk) < tokens_per_batch + 1:
            # Pad with zeros if needed (shouldn't happen with proper __len__)
            padding = torch.zeros(tokens_per_batch + 1 - len(chunk), dtype=torch.long)
            chunk = torch.cat([chunk, padding])

        # Split into batch_size sequences of block_size tokens each
        x = chunk[:-1].view(self.batch_size, self.block_size)
        y = chunk[1:].view(self.batch_size, self.block_size)

        return x, y


# ============================================================================
# Training Configuration
# ============================================================================
@dataclass
class TrainingConfig:
    # Data
    input_file: str = "input.txt"
    block_size: int = 32  # T: Short sequences for fast iterations (like reference)

    # Training
    max_steps: int = 5000  # Train for 5000 steps instead of epochs
    batch_size: int = 4  # B: Small batch size for speed (like reference)
    gradient_accumulation_steps: int = 16  # Maintain effective batch=64

    # Optimization
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 100  # Warmup for 100 steps
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every: int = 500  # Checkpoint every 500 steps

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp: bool = True  # BF16 mixed precision


# ============================================================================
# Text Generation Function
# ============================================================================
def generate_sample_text(model, prompt, tokenizer, device, max_tokens=100, temperature=0.8):
    """Generate sample text to monitor training progress"""
    model.eval()

    # Encode prompt using tokenizer
    context = torch.tensor(tokenizer.encode(prompt), dtype=torch.long).unsqueeze(0).to(device)

    with torch.no_grad():
        for _ in range(max_tokens):
            # Get predictions (use last max_position_embeddings tokens)
            context_window = context[:, -model.config.max_position_embeddings:]

            logits, _ = model(context_window)
            logits = logits[:, -1, :] / temperature

            # Sample from distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to context
            context = torch.cat([context, next_token], dim=1)

    # Decode the entire generated sequence
    generated_text = tokenizer.decode(context[0].cpu().tolist())

    model.train()
    return generated_text


# ============================================================================
# Training Loop
# ============================================================================
def train():
    print("=" * 80)
    print("SmolLM2-135M Training from Scratch")
    print("=" * 80)

    # Configuration
    model_config = SmolLM2Config()
    train_config = TrainingConfig()

    # Get device-specific configuration
    device, use_amp, amp_dtype, device_name = get_device_config()
    train_config.device = device
    train_config.use_amp = use_amp

    print(f"\nDevice Configuration:")
    print(f"  Device: {device_name}")
    print(f"  Mixed Precision: {use_amp}")
    if use_amp:
        print(f"  Precision Type: {amp_dtype}")

    # Create checkpoint directory
    os.makedirs(train_config.checkpoint_dir, exist_ok=True)

    # Load SmolLM2 tokenizer
    print("\nLoading SmolLM2 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    print(f"Tokenizer loaded: {tokenizer.__class__.__name__}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    # Load dataset
    print("\nLoading dataset...")
    dataset = TextDataset(
        train_config.input_file,
        tokenizer,
        train_config.block_size,
        train_config.batch_size
    )

    # Vocab size is already 49,152 from SmolLM2 tokenizer
    print(f"\nModel will use vocabulary size: {model_config.vocab_size}")

    # Create dataloader (batch_size=1 because batching handled in dataset)
    dataloader = DataLoader(
        dataset,
        batch_size=1,  # Dataset already returns batches of size B
        shuffle=False,  # Disable shuffle for speed (we cycle through data anyway)
        num_workers=0,
        pin_memory=True if device.type == "cuda" else False,
        persistent_workers=False  # Prevents semaphore leak warnings
    )

    # Create model
    print("\nInitializing model...")
    model = SmolLM2ForCausalLM(model_config)
    model = model.to(device)

    print(f"Model parameters: {model.num_parameters():,}")
    print(f"Device: {device}")

    # OPTIMIZATION: torch.compile() (uncomment if on Linux)
    # if hasattr(torch, 'compile'):
    #     print("Compiling model with torch.compile()...")
    #     model = torch.compile(model, mode='max-autotune')

    # Optimizer (OPTIMIZATION: AdamW with fused kernels)
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config.learning_rate,
            betas=(train_config.beta1, train_config.beta2),
            weight_decay=train_config.weight_decay,
            fused=True  # Fused optimizer
        )
        print("Using fused AdamW optimizer")
    except:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config.learning_rate,
            betas=(train_config.beta1, train_config.beta2),
            weight_decay=train_config.weight_decay
        )
        print("Using standard AdamW optimizer")

    # Learning rate scheduler (cosine with warmup) - step-based
    def get_lr(step):
        if step < train_config.warmup_steps:
            return train_config.learning_rate * (step + 1) / train_config.warmup_steps
        elif step > train_config.max_steps:
            return train_config.min_lr
        else:
            decay_ratio = (step - train_config.warmup_steps) / (train_config.max_steps - train_config.warmup_steps)
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
            return train_config.min_lr + coeff * (train_config.learning_rate - train_config.min_lr)

    # Training loop
    print("\n" + "=" * 80)
    print("Starting Training")
    print("=" * 80)
    print(f"Max steps: {train_config.max_steps}")
    print(f"Batch size: {train_config.batch_size}")
    print(f"Batches per epoch: {len(dataloader):,}")
    print(f"Gradient accumulation: {train_config.gradient_accumulation_steps}")
    print(f"Effective batch size: {train_config.batch_size * train_config.gradient_accumulation_steps}")
    print(f"Warmup steps: {train_config.warmup_steps}")
    print(f"Checkpoint every: {train_config.save_every} steps")
    print("=" * 80 + "\n")

    model.train()
    global_step = 0
    optimizer.zero_grad()

    running_loss = 0.0
    log_interval = 10  # Print stats every 10 steps
    micro_batch_count = 0

    # Pre-load all data into memory for faster iteration
    print("Pre-loading dataset into memory...")
    all_batches = []
    for batch in dataloader:
        all_batches.append(batch)
    print(f"Loaded {len(all_batches)} batches into memory\n")

    batch_idx = 0

    # Progress bar for steps
    pbar = tqdm(total=train_config.max_steps, desc="Training", dynamic_ncols=True)

    while global_step < train_config.max_steps:
        # Get next batch from pre-loaded data (cycle through)
        x, y = all_batches[batch_idx % len(all_batches)]
        batch_idx += 1

        # Remove extra batch dimension added by DataLoader (we use batch_size=1)
        x = x.squeeze(0).to(device)  # [1, B, T] -> [B, T]
        y = y.squeeze(0).to(device)  # [1, B, T] -> [B, T]

        # OPTIMIZATION: Mixed precision training (device-specific)
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                logits, loss = model(x, labels=y)
                loss = loss / train_config.gradient_accumulation_steps
        else:
            logits, loss = model(x, labels=y)
            loss = loss / train_config.gradient_accumulation_steps

        loss.backward()
        batch_loss = loss.item() * train_config.gradient_accumulation_steps
        running_loss += batch_loss
        micro_batch_count += 1

        # Gradient accumulation
        if micro_batch_count % train_config.gradient_accumulation_steps == 0:
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip)

            # Optimizer step
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1

            # Update learning rate
            current_lr = get_lr(global_step)
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr

            # Update progress bar
            pbar.update(1)
            pbar.set_postfix({'loss': f'{batch_loss:.4f}', 'lr': f'{current_lr:.2e}'})

            # Print statistics every log_interval steps
            if global_step % log_interval == 0:
                avg_loss = running_loss / train_config.gradient_accumulation_steps / log_interval
                print(f"Step {global_step:5d}/{train_config.max_steps} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"LR: {current_lr:.2e}")
                running_loss = 0.0

            # Save checkpoint and generate sample text every save_every steps
            if global_step % train_config.save_every == 0:
                checkpoint_path = os.path.join(
                    train_config.checkpoint_dir,
                    f"checkpoint_step_{global_step}.pt"
                )

                checkpoint = {
                    'global_step': global_step,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'model_config': model_config,
                    'train_config': train_config,
                    'loss': batch_loss
                }

                torch.save(checkpoint, checkpoint_path)
                print(f"\n✓ Checkpoint saved: {checkpoint_path}")

                # Generate sample text to monitor progress
                print("\n" + "-" * 80)
                print(f"Sample Generation at Step {global_step}:")
                print("-" * 80)

                # Try multiple prompts
                prompts = ["The ", "In ", "To ", "A "]
                for prompt in prompts:
                    try:
                        generated = generate_sample_text(
                            model,
                            prompt,
                            tokenizer,
                            train_config.device,
                            max_tokens=150,
                            temperature=0.7
                        )
                        print(f"Prompt: '{prompt}'")
                        print(f"Output: {generated}")
                        print()
                    except Exception as e:
                        print(f"Generation failed for prompt '{prompt}': {e}")

                print("-" * 80 + "\n")

            # Exit if we've reached max steps
            if global_step >= train_config.max_steps:
                break

    pbar.close()

    # Save final model
    final_path = os.path.join(train_config.checkpoint_dir, "final_model.pt")
    torch.save(checkpoint, final_path)
    print(f"\n✓ Final model saved: {final_path}")
    print("\n" + "=" * 80)
    print("Training Complete!")
    print("=" * 80)


if __name__ == "__main__":
    train()

