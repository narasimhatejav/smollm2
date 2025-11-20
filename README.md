# SmolLM2-135M: Training from Scratch

A complete implementation of SmolLM2-135M (135 million parameter language model) trained from scratch using PyTorch. This implementation matches the exact architecture of HuggingFace's SmolLM2-135M with modern optimizations including Grouped Query Attention, Flash Attention, and mixed precision training.

## Architecture
```
================================================================================
MODEL STRUCTURE
================================================================================
LlamaForCausalLM(
  (model): LlamaModel(
    (embed_tokens): Embedding(49152, 576)
    (layers): ModuleList(
      (0-29): 30 x LlamaDecoderLayer(
        (self_attn): LlamaAttention(
          (q_proj): Linear(in_features=576, out_features=576, bias=False)
          (k_proj): Linear(in_features=576, out_features=192, bias=False)
          (v_proj): Linear(in_features=576, out_features=192, bias=False)
          (o_proj): Linear(in_features=576, out_features=576, bias=False)
        )
        (mlp): LlamaMLP(
          (gate_proj): Linear(in_features=576, out_features=1536, bias=False)
          (up_proj): Linear(in_features=576, out_features=1536, bias=False)
          (down_proj): Linear(in_features=1536, out_features=576, bias=False)
          (act_fn): SiLUActivation()
        )
        (input_layernorm): LlamaRMSNorm((576,), eps=1e-05)
        (post_attention_layernorm): LlamaRMSNorm((576,), eps=1e-05)
      )
    )
    (norm): LlamaRMSNorm((576,), eps=1e-05)
    (rotary_emb): LlamaRotaryEmbedding()
  )
  (lm_head): Linear(in_features=576, out_features=49152, bias=False)
)

================================================================================
LAYER-BY-LAYER BREAKDOWN
================================================================================

Parameter count by layer type:
  LlamaModel                              :  134,515,008 (100.00%)
  Linear                                  :  134,479,872 (99.97%)
  ModuleList                              :  106,202,880 (78.95%)
  LlamaDecoderLayer                       :  106,202,880 (78.95%)
  LlamaMLP                                :   79,626,240 (59.20%)
  Embedding                               :   28,311,552 (21.05%)
  LlamaAttention                          :   26,542,080 (19.73%)
  LlamaRMSNorm                            :       35,136 ( 0.03%)

================================================================================
DETAILED MODULE TREE
================================================================================
```

## 📋 Table of Contents

- [Model Architecture](#model-architecture)
- [Key Features](#key-features)
- [Technical Specifications](#technical-specifications)
- [Parameter Breakdown](#parameter-breakdown)
- [Architecture Components](#architecture-components)
- [Training Optimizations](#training-optimizations)

---

## 🏗️ Model Architecture

SmolLM2-135M is a **decoder-only transformer** based on the LLaMA architecture with the following key characteristics:

```
LlamaForCausalLM
├── Embedding Layer (49,152 × 576) [tied with LM Head]
├── 30 × Transformer Decoder Layers
│   ├── Input RMSNorm
│   ├── Grouped Query Attention (9 heads, 3 KV heads)
│   │   ├── Rotary Position Embeddings (RoPE θ=100,000)
│   │   └── Flash Attention (scaled_dot_product_attention)
│   ├── Post-Attention RMSNorm
│   └── SwiGLU MLP (expansion 2.67×)
│       ├── Gate Projection (576 → 1,536)
│       ├── Up Projection (576 → 1,536)
│       └── Down Projection (1,536 → 576)
├── Final RMSNorm
└── LM Head (tied to embeddings)
```

---

## ✨ Key Features

### 1. **Grouped Query Attention (GQA)**
- **9 Query heads** share **3 Key-Value heads** (3:1 ratio)
- **Benefits**: 3× reduction in KV cache size with minimal quality loss
- Enables efficient inference on longer sequences

### 2. **Rotary Position Embeddings (RoPE)**
- **Theta**: 100,000 (10× higher than standard GPT)
- Applied to Query and Key tensors
- Better length generalization and relative position encoding

### 3. **SwiGLU Activation**
- Modern activation function: `SiLU(gate) * up`
- Smoother gradients than ReLU
- Better performance than standard FFN

### 4. **RMS Layer Normalization**
- More efficient than LayerNorm (no mean centering)
- Applied before attention and MLP blocks
- Epsilon: 1e-05

### 5. **Tied Word Embeddings**
- Input embedding and LM Head share weights
- Saves ~28.3M parameters (21% reduction)

---

## 📊 Technical Specifications

| Parameter | Value | Description |
|-----------|-------|-------------|
| **Total Parameters** | 134,515,008 | ~135 million parameters |
| **Hidden Size** | 576 | Embedding dimension |
| **Intermediate Size** | 1,536 | MLP expansion (2.67×) |
| **Number of Layers** | 30 | Transformer depth |
| **Attention Heads** | 9 | Query attention heads |
| **KV Heads** | 3 | Key-Value heads (GQA) |
| **Head Dimension** | 64 | Per-head dimension |
| **Vocabulary Size** | 49,152 | Token vocabulary |
| **Max Context Length** | 8,192 | Maximum sequence length |
| **Model Size (BF16)** | ~257 MB | Half precision |
| **Model Size (FP32)** | ~513 MB | Full precision |

---

## 🔢 Parameter Breakdown

### Component Distribution

```
Total: 134,515,008 parameters

1. Embeddings (tied):          28,311,552 (21.05%)
   - vocab_size × hidden_size
   - 49,152 × 576 = 28,311,552

2. 30 Transformer Layers:     106,202,880 (78.95%)

   Per Layer (3,540,096 params):

   a) Attention (884,736 params):
      - Q Projection: 576 × 576     = 331,776
      - K Projection: 576 × 192     = 110,592
      - V Projection: 576 × 192     = 110,592
      - O Projection: 576 × 576     = 331,776

   b) MLP (2,654,208 params):
      - Gate Projection: 576 × 1,536 = 884,736
      - Up Projection:   576 × 1,536 = 884,736
      - Down Projection: 1,536 × 576 = 884,736

   c) Normalization (1,152 params):
      - Input RMSNorm:      576
      - Post-Attn RMSNorm:  576

3. Final Normalization:           576 (0.00%)
   - Final RMSNorm:        576
```

### Memory Footprint by Precision

| Precision | Size | Use Case |
|-----------|------|----------|
| FP32 | 513.13 MB | Training (uncommon) |
| BF16 | 256.57 MB | **Training (recommended)** |
| FP16 | 256.57 MB | Inference |
| INT8 | 128.28 MB | Quantized inference |

---

## 🧩 Architecture Components

### 1. Grouped Query Attention (GQA)

**Standard Multi-Head Attention** uses independent K, V for each head:
```
Q: 9 heads × 64 dim = 576
K: 9 heads × 64 dim = 576
V: 9 heads × 64 dim = 576
```

**Grouped Query Attention** shares K, V across groups:
```
Q: 9 heads × 64 dim = 576
K: 3 heads × 64 dim = 192  (3× reduction!)
V: 3 heads × 64 dim = 192  (3× reduction!)

Each KV head is shared by 3 query heads
```

**Benefits**:
- **KV Cache Size**: Reduced from 576 to 192 (3× smaller)
- **Memory Savings**: 67% less KV cache memory
- **Speed**: Faster inference with minimal quality loss

### 2. Rotary Position Embeddings (RoPE)


**Advantages**:
- Relative position encoding (distance-based)
- Better extrapolation to longer sequences
- No need for learned position embeddings

**Theta = 100,000**: Higher than standard (10,000) for better long-context performance

### 3. SwiGLU MLP

Traditional FFN: `FFN(x) = W2 * ReLU(W1 * x)`

SwiGLU FFN: `SwiGLU(x) = W_down * (SiLU(W_gate * x) ⊙ W_up * x)`


**SiLU (Swish)**: `SiLU(x) = x * sigmoid(x)`
- Smooth, non-monotonic activation
- Better gradient flow than ReLU

### 4. RMS Normalization

**Benefits**:
- Simpler computation (no mean centering)
- Faster training and inference
- Equivalent performance to LayerNorm

### 5. Flash Attention

Standard attention materializes full attention matrix:
```
Memory: O(seq_len²)
For 2048 tokens: 2048 × 2048 = 4.2M elements
```

Flash Attention uses tiling and recomputation:
```
Memory: O(seq_len)
For 2048 tokens: ~2048 elements
Reduction: 97% memory savings!
```

**Implementation**: Uses PyTorch's `F.scaled_dot_product_attention`

---

## ⚡ Training Optimizations

### 1. TensorFloat32 (TF32)

- **Speedup**: 8× faster matrix multiplications on Ampere+ GPUs
- **Accuracy**: Negligible impact
- **One line** of code!

### 2. Mixed Precision (BF16)

- **Memory**: 50% reduction
- **Speed**: ~2× faster
- **Stability**: Better than FP16 (no loss scaling needed)

### 3. Optimized Optimizer (AdamW)

### 4. Learning Rate Schedule
- **Warmup**: Linear warmup for first 100 steps
- **Decay**: Cosine annealing to 10% of peak LR
- **Peak LR**: 6e-4

## LOGS

```
narasimhateja@adas-MacBook-Pro smollm2 % uv run train_from_scratch.py
================================================================================
SmolLM2-135M Training from Scratch
================================================================================

Device Configuration:
  Device: Apple Silicon (MPS)
  Mixed Precision: True
  Precision Type: torch.float16

Loading SmolLM2 tokenizer...
Tokenizer loaded: GPT2TokenizerFast
Vocabulary size: 49152

Loading dataset...
Tokenizing text from input.txt...
Dataset loaded from input.txt
Total characters: 1,115,394
Vocabulary size: 49152
Total tokens: 340,992
Compression ratio: 3.27 chars/token
Tokens per batch: 128 (4 sequences × 32 tokens)
Number of batches: 2,664

Model will use vocabulary size: 49152

Initializing model...
Model parameters: 134,515,008
Device: mps
Using fused AdamW optimizer

================================================================================
Starting Training
================================================================================
Max steps: 5000
Batch size: 4
Batches per epoch: 2,664
Gradient accumulation: 16
Effective batch size: 64
Warmup steps: 100
Checkpoint every: 500 steps
================================================================================


Training:   0%|▏                                                                                                                        | 10/5000 [00:15<2:03:22,  1.48s/it, loss=9.4818, lr=6.60e-05]Step    10/5000 | Loss: 10.0952 | LR: 6.60e-05
Training:   0%|▍                                                                                                                        | 20/5000 [00:30<2:03:00,  1.48s/it, loss=8.0474, lr=1.26e-04]Step    20/5000 | Loss: 8.6607 | LR: 1.26e-04
Training:   1%|▋                                                                                                                        | 30/5000 [00:44<2:03:28,  1.49s/it, loss=8.2378, lr=1.86e-04]Step    30/5000 | Loss: 8.3308 | LR: 1.86e-04
Training:   1%|▉                                                                                                                        | 40/5000 [00:59<2:03:19,  1.49s/it, loss=7.8746, lr=2.46e-04]Step    40/5000 | Loss: 7.7541 | LR: 2.46e-04
Training:   1%|█▏                                                                                                                       | 50/5000 [01:14<2:03:40,  1.50s/it, loss=7.1603, lr=3.06e-04]Step    50/5000 | Loss: 7.4412 | LR: 3.06e-04
Training:   1%|█▍                                                                                                                       | 60/5000 [01:29<2:03:07,  1.50s/it, loss=6.8486, lr=3.66e-04]Step    60/5000 | Loss: 7.1024 | LR: 3.66e-04
Training:   1%|█▋                                                                                                                       | 70/5000 [01:44<2:02:30,  1.49s/it, loss=5.9868, lr=4.26e-04]Step    70/5000 | Loss: 6.6753 | LR: 4.26e-04
Training:   2%|█▉                                                                                                                       | 80/5000 [01:59<2:02:26,  1.49s/it, loss=6.0447, lr=4.86e-04]Step    80/5000 | Loss: 6.4083 | LR: 4.86e-04
Training:   2%|██▏                                                                                                                      | 90/5000 [02:14<2:02:40,  1.50s/it, loss=6.8030, lr=5.46e-04]Step    90/5000 | Loss: 6.3493 | LR: 5.46e-04
Training:   2%|██▍                                                                                                                     | 100/5000 [02:29<2:02:20,  1.50s/it, loss=5.5227, lr=6.00e-04]Step   100/5000 | Loss: 6.1748 | LR: 6.00e-04
Training:   2%|██▋                                                                                                                     | 110/5000 [02:44<2:01:48,  1.49s/it, loss=6.2582, lr=6.00e-04]Step   110/5000 | Loss: 6.2421 | LR: 6.00e-04
Training:   2%|██▉                                                                                                                     | 120/5000 [02:59<2:01:43,  1.50s/it, loss=5.8397, lr=6.00e-04]Step   120/5000 | Loss: 6.4382 | LR: 6.00e-04
Training:   3%|███                                                                                                                     | 130/5000 [03:14<2:01:33,  1.50s/it, loss=5.9259, lr=6.00e-04]Step   130/5000 | Loss: 6.2007 | LR: 6.00e-04
Training:   3%|███▎                                                                                                                    | 140/5000 [03:29<2:01:05,  1.50s/it, loss=5.5854, lr=6.00e-04]Step   140/5000 | Loss: 6.1035 | LR: 6.00e-04
Training:   3%|███▌                                                                                                                    | 150/5000 [03:44<2:00:41,  1.49s/it, loss=6.7931, lr=6.00e-04]Step   150/5000 | Loss: 6.0646 | LR: 6.00e-04
Training:   3%|███▊                                                                                                                    | 160/5000 [03:59<2:00:23,  1.49s/it, loss=5.4522, lr=6.00e-04]Step   160/5000 | Loss: 5.8406 | LR: 6.00e-04
Training:   3%|████                                                                                                                    | 170/5000 [04:14<2:01:19,  1.51s/it, loss=6.7210, lr=6.00e-04]Step   170/5000 | Loss: 6.3310 | LR: 6.00e-04
Training:   4%|████▎                                                                                                                   | 180/5000 [04:29<2:00:13,  1.50s/it, loss=5.0534, lr=6.00e-04]Step   180/5000 | Loss: 5.9561 | LR: 6.00e-04
Training:   4%|████▌                                                                                                                   | 190/5000 [04:44<1:59:49,  1.49s/it, loss=6.4239, lr=6.00e-04]Step   190/5000 | Loss: 5.8804 | LR: 6.00e-04
Training:   4%|████▊                                                                                                                   | 200/5000 [04:59<1:59:33,  1.49s/it, loss=6.1232, lr=5.99e-04]Step   200/5000 | Loss: 6.3960 | LR: 5.99e-04
Training:   4%|█████                                                                                                                   | 210/5000 [05:14<1:59:33,  1.50s/it, loss=5.7381, lr=5.99e-04]Step   210/5000 | Loss: 6.2296 | LR: 5.99e-04
Training:   4%|█████▎                                                                                                                  | 220/5000 [05:29<1:59:02,  1.49s/it, loss=6.7620, lr=5.99e-04]Step   220/5000 | Loss: 6.4651 | LR: 5.99e-04
Training:   5%|█████▌                                                                                                                  | 230/5000 [05:44<1:58:42,  1.49s/it, loss=5.9143, lr=5.99e-04]Step   230/5000 | Loss: 6.3395 | LR: 5.99e-04
Training:   5%|█████▊                                                                                                                  | 240/5000 [05:59<1:58:25,  1.49s/it, loss=6.2054, lr=5.99e-04]Step   240/5000 | Loss: 6.4599 | LR: 5.99e-04
Training:   5%|██████                                                                                                                  | 250/5000 [06:14<1:58:50,  1.50s/it, loss=6.5056, lr=5.99e-04]Step   250/5000 | Loss: 6.3980 | LR: 5.99e-04
Training:   5%|██████▏                                                                                                                 | 260/5000 [06:29<2:00:12,  1.52s/it, loss=7.0552, lr=5.99e-04]Step   260/5000 | Loss: 6.6430 | LR: 5.99e-04
Training:   5%|██████▍                                                                                                                 | 270/5000 [06:45<1:58:18,  1.50s/it, loss=6.3055, lr=5.98e-04]Step   270/5000 | Loss: 6.4189 | LR: 5.98e-04
Training:   6%|██████▋                                                                                                                 | 280/5000 [07:00<1:59:10,  1.51s/it, loss=6.6907, lr=5.98e-04]Step   280/5000 | Loss: 6.5538 | LR: 5.98e-04
Training:   6%|██████▉                                                                                                                 | 290/5000 [07:15<1:59:22,  1.52s/it, loss=7.1880, lr=5.98e-04]Step   290/5000 | Loss: 6.6290 | LR: 5.98e-04
Training:   6%|███████▏                                                                                                                | 300/5000 [07:30<2:02:16,  1.56s/it, loss=6.6874, lr=5.98e-04]Step   300/5000 | Loss: 6.5170 | LR: 5.98e-04
Training:   6%|███████▍                                                                                                                | 310/5000 [07:46<2:00:48,  1.55s/it, loss=6.3655, lr=5.98e-04]Step   310/5000 | Loss: 6.6312 | LR: 5.98e-04
Training:   6%|███████▋                                                                                                                | 320/5000 [08:01<2:01:11,  1.55s/it, loss=6.2612, lr=5.97e-04]Step   320/5000 | Loss: 6.7536 | LR: 5.97e-04
Training:   7%|███████▉                                                                                                                | 330/5000 [08:17<2:04:37,  1.60s/it, loss=7.1492, lr=5.97e-04]Step   330/5000 | Loss: 6.5764 | LR: 5.97e-04
Training:   7%|████████▏                                                                                                               | 340/5000 [08:33<2:02:46,  1.58s/it, loss=7.1166, lr=5.97e-04]Step   340/5000 | Loss: 6.8876 | LR: 5.97e-04
Training:   7%|████████▍                                                                                                               | 350/5000 [08:48<2:02:38,  1.58s/it, loss=6.0941, lr=5.97e-04]Step   350/5000 | Loss: 6.5920 | LR: 5.97e-04
Training:   7%|████████▋                                                                                                               | 360/5000 [09:04<1:56:40,  1.51s/it, loss=6.9693, lr=5.96e-04]Step   360/5000 | Loss: 6.7177 | LR: 5.96e-04
Training:   7%|████████▉                                                                                                               | 370/5000 [09:19<1:56:03,  1.50s/it, loss=6.5160, lr=5.96e-04]Step   370/5000 | Loss: 6.7748 | LR: 5.96e-04
Training:   8%|█████████                                                                                                               | 380/5000 [09:34<1:56:15,  1.51s/it, loss=6.6211, lr=5.96e-04]Step   380/5000 | Loss: 6.8706 | LR: 5.96e-04
Training:   8%|█████████▎                                                                                                              | 390/5000 [09:49<1:55:22,  1.50s/it, loss=7.1178, lr=5.95e-04]Step   390/5000 | Loss: 6.9090 | LR: 5.95e-04
Training:   8%|█████████▌                                                                                                              | 400/5000 [10:04<1:54:46,  1.50s/it, loss=6.6679, lr=5.95e-04]Step   400/5000 | Loss: 6.6942 | LR: 5.95e-04
Training:   8%|█████████▊                                                                                                              | 410/5000 [10:19<1:54:39,  1.50s/it, loss=6.4657, lr=5.95e-04]Step   410/5000 | Loss: 6.7178 | LR: 5.95e-04
Training:   8%|██████████                                                                                                              | 420/5000 [10:34<1:54:06,  1.49s/it, loss=6.8132, lr=5.94e-04]Step   420/5000 | Loss: 6.5541 | LR: 5.94e-04
Training:   9%|██████████▎                                                                                                             | 430/5000 [10:49<1:53:49,  1.49s/it, loss=6.5895, lr=5.94e-04]Step   430/5000 | Loss: 6.6536 | LR: 5.94e-04
Training:   9%|██████████▌                                                                                                             | 440/5000 [11:04<1:54:55,  1.51s/it, loss=6.9487, lr=5.94e-04]Step   440/5000 | Loss: 6.5999 | LR: 5.94e-04
Training:   9%|██████████▊                                                                                                             | 450/5000 [11:19<1:53:46,  1.50s/it, loss=6.9398, lr=5.93e-04]Step   450/5000 | Loss: 6.7287 | LR: 5.93e-04
Training:   9%|███████████                                                                                                             | 460/5000 [11:34<1:53:13,  1.50s/it, loss=7.0759, lr=5.93e-04]Step   460/5000 | Loss: 6.5846 | LR: 5.93e-04
Training:   9%|███████████▎                                                                                                            | 470/5000 [11:49<1:53:00,  1.50s/it, loss=6.4961, lr=5.92e-04]Step   470/5000 | Loss: 6.5787 | LR: 5.92e-04
Training:  10%|███████████▌                                                                                                            | 480/5000 [12:04<1:52:49,  1.50s/it, loss=7.1089, lr=5.92e-04]Step   480/5000 | Loss: 6.5472 | LR: 5.92e-04
Training:  10%|███████████▊                                                                                                            | 490/5000 [12:19<1:52:36,  1.50s/it, loss=6.5770, lr=5.92e-04]Step   490/5000 | Loss: 6.5295 | LR: 5.92e-04
Training:  10%|████████████                                                                                                            | 500/5000 [12:34<1:52:26,  1.50s/it, loss=7.2542, lr=5.91e-04]Step   500/5000 | Loss: 6.5617 | LR: 5.91e-04

✓ Checkpoint saved: checkpoints/checkpoint_step_500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 500:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The  a'
,'
 with. I:
,!
: the me's
 own to is, his:,IO

!,, now and,
 the and,
,
IO,
 but been



It the

, come


,

:
 stomach:
, that

 and the
,
With:.
, thee
 for the!

,
 before,With thou
IO the:
T,

oughio



 asTo
:
,
 now:: thou mistress sir
Well


:
I
Disclaimer

;

 caterpillars, the of but.IN's: Min



Prompt: 'In '
Output: In  thy
.

 therefore,;,

 have


 to
,
 I of


'll!
 a
Even:,

.
 keep or t is the
 this,T



ance,
, thee.


 th:G is

 toed and

 to
.
:
'll all
 not did
 d
 toWhat
A


,io
 didIO

: advice
 Iid
 a
 inio. thee

 and
,:::,: in
! will



:;
 you
,:, never
,;

.
 the,
:?.


Prompt: 'To '
Output: To 
,

 IIO?.
: name
.
, not-et
 am
 and.
:::,

 the the,;
 the.;, moreio
, her,

 she pleasant

 to I
 father

 wouldus,



,


,


 mad be, or

,

 and
 ofoth.



,


: is comes,
 a
,
 our.
 no:
 him, daughterIO
,
 servants
 the

Whatio


 the


 hold's.,
:,
Why have:.
IO,
 or:
.

Prompt: 'A '
Output: A oth.

 when thee tell..
 the
 you,
:.

Who be,
, father


 she
io lords:


 the
,
 better be a
 they
 sheL
And..
 is
.
.
 of:
 be.G

:






 f,The with,
, thy.



.
: that I theMen!



 I

: the, the


?: master





, a
,!

 your
:



 a it?io all it
,
:



 and



--------------------------------------------------------------------------------

Training:  10%|████████████▏                                                                                                           | 510/5000 [13:14<2:16:19,  1.82s/it, loss=6.4657, lr=5.91e-04]Step   510/5000 | Loss: 6.6115 | LR: 5.91e-04
Training:  10%|████████████▍                                                                                                           | 520/5000 [13:29<1:53:17,  1.52s/it, loss=6.8766, lr=5.90e-04]Step   520/5000 | Loss: 6.3252 | LR: 5.90e-04
Training:  11%|████████████▋                                                                                                           | 530/5000 [13:44<1:54:47,  1.54s/it, loss=6.0121, lr=5.90e-04]Step   530/5000 | Loss: 6.6382 | LR: 5.90e-04
Training:  11%|████████████▉                                                                                                           | 540/5000 [14:00<2:08:37,  1.73s/it, loss=6.4431, lr=5.89e-04]Step   540/5000 | Loss: 6.5312 | LR: 5.89e-04
Training:  11%|█████████████▏                                                                                                          | 550/5000 [14:15<1:52:18,  1.51s/it, loss=6.5678, lr=5.89e-04]Step   550/5000 | Loss: 6.7185 | LR: 5.89e-04
Training:  11%|█████████████▍                                                                                                          | 560/5000 [14:31<1:52:59,  1.53s/it, loss=6.6816, lr=5.88e-04]Step   560/5000 | Loss: 6.6743 | LR: 5.88e-04
Training:  11%|█████████████▋                                                                                                          | 570/5000 [14:46<1:51:16,  1.51s/it, loss=6.7564, lr=5.88e-04]Step   570/5000 | Loss: 6.5769 | LR: 5.88e-04
Training:  12%|█████████████▉                                                                                                          | 580/5000 [15:01<1:51:39,  1.52s/it, loss=5.9734, lr=5.87e-04]Step   580/5000 | Loss: 6.4734 | LR: 5.87e-04
Training:  12%|██████████████▏                                                                                                         | 590/5000 [15:16<1:52:42,  1.53s/it, loss=7.0380, lr=5.87e-04]Step   590/5000 | Loss: 6.5322 | LR: 5.87e-04
Training:  12%|██████████████▍                                                                                                         | 600/5000 [15:32<1:55:32,  1.58s/it, loss=6.2170, lr=5.86e-04]Step   600/5000 | Loss: 6.5297 | LR: 5.86e-04
Training:  12%|██████████████▋                                                                                                         | 610/5000 [15:47<1:54:20,  1.56s/it, loss=6.6111, lr=5.86e-04]Step   610/5000 | Loss: 6.5541 | LR: 5.86e-04
Training:  12%|██████████████▉                                                                                                         | 620/5000 [16:03<1:57:42,  1.61s/it, loss=6.3887, lr=5.85e-04]Step   620/5000 | Loss: 6.5983 | LR: 5.85e-04
Training:  13%|███████████████                                                                                                         | 630/5000 [16:19<1:55:02,  1.58s/it, loss=7.0558, lr=5.85e-04]Step   630/5000 | Loss: 6.4528 | LR: 5.85e-04
Training:  13%|███████████████▎                                                                                                        | 640/5000 [16:34<1:52:33,  1.55s/it, loss=6.7662, lr=5.84e-04]Step   640/5000 | Loss: 6.5050 | LR: 5.84e-04
Training:  13%|███████████████▌                                                                                                        | 650/5000 [16:49<1:48:59,  1.50s/it, loss=6.5844, lr=5.83e-04]Step   650/5000 | Loss: 6.4760 | LR: 5.83e-04
Training:  13%|███████████████▊                                                                                                        | 660/5000 [17:04<1:48:45,  1.50s/it, loss=5.7792, lr=5.83e-04]Step   660/5000 | Loss: 6.3564 | LR: 5.83e-04
Training:  13%|████████████████                                                                                                        | 670/5000 [17:19<1:48:49,  1.51s/it, loss=6.3179, lr=5.82e-04]Step   670/5000 | Loss: 6.6796 | LR: 5.82e-04
Training:  14%|████████████████▎                                                                                                       | 680/5000 [17:34<1:48:08,  1.50s/it, loss=6.1195, lr=5.82e-04]Step   680/5000 | Loss: 6.4596 | LR: 5.82e-04
Training:  14%|████████████████▌                                                                                                       | 690/5000 [17:49<1:48:25,  1.51s/it, loss=6.6326, lr=5.81e-04]Step   690/5000 | Loss: 6.3801 | LR: 5.81e-04
Training:  14%|████████████████▊                                                                                                       | 700/5000 [18:04<1:47:48,  1.50s/it, loss=6.3482, lr=5.80e-04]Step   700/5000 | Loss: 6.6286 | LR: 5.80e-04
Training:  14%|█████████████████                                                                                                       | 710/5000 [18:20<1:49:37,  1.53s/it, loss=6.7526, lr=5.80e-04]Step   710/5000 | Loss: 6.5292 | LR: 5.80e-04
Training:  14%|█████████████████▎                                                                                                      | 720/5000 [18:35<1:47:11,  1.50s/it, loss=6.2584, lr=5.79e-04]Step   720/5000 | Loss: 6.6947 | LR: 5.79e-04
Training:  15%|█████████████████▌                                                                                                      | 730/5000 [18:50<1:46:48,  1.50s/it, loss=6.5386, lr=5.78e-04]Step   730/5000 | Loss: 6.5400 | LR: 5.78e-04
Training:  15%|█████████████████▊                                                                                                      | 740/5000 [19:05<1:46:41,  1.50s/it, loss=6.5423, lr=5.78e-04]Step   740/5000 | Loss: 6.5907 | LR: 5.78e-04
Training:  15%|██████████████████                                                                                                      | 750/5000 [19:20<1:46:25,  1.50s/it, loss=6.1723, lr=5.77e-04]Step   750/5000 | Loss: 6.4426 | LR: 5.77e-04
Training:  15%|██████████████████▏                                                                                                     | 760/5000 [19:35<1:46:05,  1.50s/it, loss=6.5810, lr=5.76e-04]Step   760/5000 | Loss: 6.5428 | LR: 5.76e-04
Training:  15%|██████████████████▍                                                                                                     | 770/5000 [19:50<1:45:57,  1.50s/it, loss=6.2954, lr=5.75e-04]Step   770/5000 | Loss: 6.4474 | LR: 5.75e-04
Training:  16%|██████████████████▋                                                                                                     | 780/5000 [20:05<1:45:36,  1.50s/it, loss=6.9748, lr=5.75e-04]Step   780/5000 | Loss: 6.5796 | LR: 5.75e-04
Training:  16%|██████████████████▉                                                                                                     | 790/5000 [20:21<1:46:59,  1.52s/it, loss=6.1269, lr=5.74e-04]Step   790/5000 | Loss: 6.5356 | LR: 5.74e-04
Training:  16%|███████████████████▏                                                                                                    | 800/5000 [20:36<1:45:49,  1.51s/it, loss=6.6580, lr=5.73e-04]Step   800/5000 | Loss: 6.4703 | LR: 5.73e-04
Training:  16%|███████████████████▍                                                                                                    | 810/5000 [20:51<1:44:03,  1.49s/it, loss=6.6306, lr=5.73e-04]Step   810/5000 | Loss: 6.4259 | LR: 5.73e-04
Training:  16%|███████████████████▋                                                                                                    | 820/5000 [21:06<1:47:13,  1.54s/it, loss=6.5070, lr=5.72e-04]Step   820/5000 | Loss: 6.5226 | LR: 5.72e-04
Training:  17%|███████████████████▉                                                                                                    | 830/5000 [21:21<1:44:55,  1.51s/it, loss=6.7597, lr=5.71e-04]Step   830/5000 | Loss: 6.4031 | LR: 5.71e-04
Training:  17%|████████████████████▏                                                                                                   | 840/5000 [21:36<1:45:29,  1.52s/it, loss=6.5113, lr=5.70e-04]Step   840/5000 | Loss: 6.6382 | LR: 5.70e-04
Training:  17%|████████████████████▍                                                                                                   | 850/5000 [21:52<1:46:48,  1.54s/it, loss=6.3539, lr=5.69e-04]Step   850/5000 | Loss: 6.3418 | LR: 5.69e-04
Training:  17%|████████████████████▋                                                                                                   | 860/5000 [22:08<1:52:54,  1.64s/it, loss=6.7704, lr=5.69e-04]Step   860/5000 | Loss: 6.4844 | LR: 5.69e-04
Training:  17%|████████████████████▉                                                                                                   | 870/5000 [22:23<1:44:09,  1.51s/it, loss=6.6160, lr=5.68e-04]Step   870/5000 | Loss: 6.5168 | LR: 5.68e-04
Training:  18%|█████████████████████                                                                                                   | 880/5000 [22:38<1:43:16,  1.50s/it, loss=6.7180, lr=5.67e-04]Step   880/5000 | Loss: 6.5896 | LR: 5.67e-04
Training:  18%|█████████████████████▎                                                                                                  | 890/5000 [22:54<1:44:50,  1.53s/it, loss=6.3038, lr=5.66e-04]Step   890/5000 | Loss: 6.6842 | LR: 5.66e-04
Training:  18%|█████████████████████▌                                                                                                  | 900/5000 [23:09<1:43:22,  1.51s/it, loss=6.1381, lr=5.65e-04]Step   900/5000 | Loss: 6.5208 | LR: 5.65e-04
Training:  18%|█████████████████████▊                                                                                                  | 910/5000 [23:24<1:42:38,  1.51s/it, loss=6.5849, lr=5.64e-04]Step   910/5000 | Loss: 6.5634 | LR: 5.64e-04
Training:  18%|██████████████████████                                                                                                  | 920/5000 [23:39<1:43:44,  1.53s/it, loss=6.8665, lr=5.64e-04]Step   920/5000 | Loss: 6.4174 | LR: 5.64e-04
Training:  19%|██████████████████████▎                                                                                                 | 930/5000 [23:54<1:42:17,  1.51s/it, loss=6.6628, lr=5.63e-04]Step   930/5000 | Loss: 6.5373 | LR: 5.63e-04
Training:  19%|██████████████████████▌                                                                                                 | 940/5000 [24:09<1:42:30,  1.52s/it, loss=6.7896, lr=5.62e-04]Step   940/5000 | Loss: 6.4982 | LR: 5.62e-04
Training:  19%|██████████████████████▊                                                                                                 | 950/5000 [24:24<1:41:37,  1.51s/it, loss=6.8975, lr=5.61e-04]Step   950/5000 | Loss: 6.6176 | LR: 5.61e-04
Training:  19%|███████████████████████                                                                                                 | 960/5000 [24:40<1:44:05,  1.55s/it, loss=6.4708, lr=5.60e-04]Step   960/5000 | Loss: 6.4729 | LR: 5.60e-04
Training:  19%|███████████████████████▎                                                                                                | 970/5000 [24:55<1:43:29,  1.54s/it, loss=6.6115, lr=5.59e-04]Step   970/5000 | Loss: 6.4663 | LR: 5.59e-04
Training:  20%|███████████████████████▌                                                                                                | 980/5000 [25:10<1:41:34,  1.52s/it, loss=6.1626, lr=5.58e-04]Step   980/5000 | Loss: 6.4767 | LR: 5.58e-04
Training:  20%|███████████████████████▊                                                                                                | 990/5000 [25:25<1:41:08,  1.51s/it, loss=5.9130, lr=5.57e-04]Step   990/5000 | Loss: 6.4298 | LR: 5.57e-04
Training:  20%|███████████████████████▊                                                                                               | 1000/5000 [25:41<1:41:44,  1.53s/it, loss=6.6625, lr=5.56e-04]Step  1000/5000 | Loss: 6.5021 | LR: 5.56e-04

✓ Checkpoint saved: checkpoints/checkpoint_step_1000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 1000:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The 

 stop
,ENTy, me
 maid.: to

?.!,


 isIO,. the',



.,
 my:
;


 of:

;
,
 theIO.
,
 it.
,
HereWhich
, the
,, thou

 isA: is


emaker.,,
 still
:
 is,
:
 coming
IO
 the name,.
 royalty
:
:

-

,
,
 the the
 my
,
 I, be myselfP l for
P;
.




I
T
.,



Prompt: 'In '
Output: In  one.
.
,IO
.Dina the




:
,
 the,
 then in:
UC,
'd
:


 fromt
H;To

 the

, must
', isGo


,
 a,,
,,
. to
 in paint thou

 more a,

. all
.
 you, me





G;.: be
IO
: to,
 father.
; the


,


. of:I
 now it by to

:
, no: ofT





 the
 in
Ton aio

Prompt: 'To '
Output: To ly
:


 the
 in
 and! I.
, not

:
,:
:
ENT my
ascal


: and youage
,
 one



ion what.K of
 ofIO to,,,
: is and house. the



.A
: pray, torah




io, I true,What and what so,



,
;
 what you
 I

 as like, when, theAnd,


:,.

 me her of
. such father



:
 and,LA
.

 of notIO

,ent;:

Prompt: 'A '
Output: A , I
 for!

 be
 ent now the

 besides
 is

,'ll
 the

 have

 so




.tis

IST, of and

,!:,
ress

 painted's me
: well good
T
,
:
,

 father
:
 how he,



 my namear
Well av,h's my take
,



,How
 and more meatB the
: stars


,
: hear tw
,,IO go






A; me.,
 they.

.!




olds

,

--------------------------------------------------------------------------------

--------------------------------------------------------------------------------

Training:  20%|████████████████████████                                                                                               | 1010/5000 [26:12<1:58:46,  1.79s/it, loss=6.5771, lr=5.55e-04]Step  1010/5000 | Loss: 6.5770 | LR: 5.55e-04
Training:  20%|████████████████████████▎                                                                                              | 1020/5000 [26:27<1:41:27,  1.53s/it, loss=6.8861, lr=5.54e-04]Step  1020/5000 | Loss: 6.3004 | LR: 5.54e-04
Training:  21%|████████████████████████▌                                                                                              | 1030/5000 [26:42<1:40:24,  1.52s/it, loss=6.6348, lr=5.53e-04]Step  1030/5000 | Loss: 6.5907 | LR: 5.53e-04
Training:  21%|████████████████████████▊                                                                                              | 1040/5000 [26:58<1:43:03,  1.56s/it, loss=6.9537, lr=5.52e-04]Step  1040/5000 | Loss: 6.5040 | LR: 5.52e-04
Training:  21%|████████████████████████▉                                                                                              | 1050/5000 [27:14<1:40:59,  1.53s/it, loss=6.6756, lr=5.51e-04]Step  1050/5000 | Loss: 6.6573 | LR: 5.51e-04
Training:  21%|█████████████████████████▏                                                                                             | 1060/5000 [27:29<1:39:29,  1.52s/it, loss=6.5409, lr=5.50e-04]Step  1060/5000 | Loss: 6.6235 | LR: 5.50e-04
Training:  21%|█████████████████████████▍                                                                                             | 1070/5000 [27:44<1:40:19,  1.53s/it, loss=6.3188, lr=5.49e-04]Step  1070/5000 | Loss: 6.5488 | LR: 5.49e-04
Training:  22%|█████████████████████████▋                                                                                             | 1080/5000 [28:00<1:46:09,  1.62s/it, loss=6.4790, lr=5.48e-04]Step  1080/5000 | Loss: 6.4654 | LR: 5.48e-04
Training:  22%|█████████████████████████▉                                                                                             | 1090/5000 [28:16<1:45:42,  1.62s/it, loss=6.3632, lr=5.47e-04]Step  1090/5000 | Loss: 6.5142 | LR: 5.47e-04
Training:  22%|██████████████████████████▏                                                                                            | 1100/5000 [28:33<1:48:02,  1.66s/it, loss=6.4567, lr=5.46e-04]Step  1100/5000 | Loss: 6.4912 | LR: 5.46e-04
Training:  22%|██████████████████████████▍                                                                                            | 1110/5000 [28:48<1:39:06,  1.53s/it, loss=6.3420, lr=5.45e-04]Step  1110/5000 | Loss: 6.5417 | LR: 5.45e-04
Training:  22%|██████████████████████████▋                                                                                            | 1120/5000 [29:03<1:37:24,  1.51s/it, loss=6.7944, lr=5.44e-04]Step  1120/5000 | Loss: 6.5955 | LR: 5.44e-04
Training:  23%|██████████████████████████▉                                                                                            | 1130/5000 [29:19<1:39:05,  1.54s/it, loss=6.2562, lr=5.43e-04]Step  1130/5000 | Loss: 6.4490 | LR: 5.43e-04
Training:  23%|███████████████████████████▏                                                                                           | 1140/5000 [29:34<1:36:20,  1.50s/it, loss=6.0964, lr=5.42e-04]Step  1140/5000 | Loss: 6.5005 | LR: 5.42e-04
Training:  23%|███████████████████████████▎                                                                                           | 1150/5000 [29:48<1:35:38,  1.49s/it, loss=6.4659, lr=5.41e-04]Step  1150/5000 | Loss: 6.4750 | LR: 5.41e-04
Training:  23%|███████████████████████████▌                                                                                           | 1160/5000 [30:03<1:35:55,  1.50s/it, loss=6.8593, lr=5.40e-04]Step  1160/5000 | Loss: 6.3522 | LR: 5.40e-04
Training:  23%|███████████████████████████▊                                                                                           | 1170/5000 [30:18<1:35:39,  1.50s/it, loss=6.3571, lr=5.39e-04]Step  1170/5000 | Loss: 6.6817 | LR: 5.39e-04
Training:  24%|████████████████████████████                                                                                           | 1180/5000 [30:33<1:34:52,  1.49s/it, loss=6.4278, lr=5.38e-04]Step  1180/5000 | Loss: 6.4425 | LR: 5.38e-04
Training:  24%|████████████████████████████▎                                                                                          | 1190/5000 [30:49<1:36:04,  1.51s/it, loss=6.9443, lr=5.37e-04]Step  1190/5000 | Loss: 6.4028 | LR: 5.37e-04
Training:  24%|████████████████████████████▌                                                                                          | 1200/5000 [31:04<1:39:13,  1.57s/it, loss=6.5727, lr=5.36e-04]Step  1200/5000 | Loss: 6.5759 | LR: 5.36e-04
Training:  24%|████████████████████████████▊                                                                                          | 1210/5000 [31:20<1:43:13,  1.63s/it, loss=6.6721, lr=5.34e-04]Step  1210/5000 | Loss: 6.5407 | LR: 5.34e-04
Training:  24%|█████████████████████████████                                                                                          | 1220/5000 [31:36<1:35:11,  1.51s/it, loss=6.6147, lr=5.33e-04]Step  1220/5000 | Loss: 6.7016 | LR: 5.33e-04
Training:  25%|█████████████████████████████▎                                                                                         | 1230/5000 [31:51<1:33:47,  1.49s/it, loss=6.5806, lr=5.32e-04]Step  1230/5000 | Loss: 6.5416 | LR: 5.32e-04
Training:  25%|█████████████████████████████▌                                                                                         | 1240/5000 [32:06<1:37:39,  1.56s/it, loss=6.4788, lr=5.31e-04]Step  1240/5000 | Loss: 6.5911 | LR: 5.31e-04
Training:  25%|█████████████████████████████▊                                                                                         | 1250/5000 [32:22<1:38:01,  1.57s/it, loss=6.2599, lr=5.30e-04]Step  1250/5000 | Loss: 6.4683 | LR: 5.30e-04
Training:  25%|█████████████████████████████▉                                                                                         | 1260/5000 [32:38<1:38:18,  1.58s/it, loss=6.4407, lr=5.29e-04]Step  1260/5000 | Loss: 6.5417 | LR: 5.29e-04
Training:  25%|██████████████████████████████▏                                                                                        | 1270/5000 [32:54<1:39:07,  1.59s/it, loss=6.2772, lr=5.28e-04]Step  1270/5000 | Loss: 6.4445 | LR: 5.28e-04
Training:  26%|██████████████████████████████▍                                                                                        | 1280/5000 [33:09<1:34:29,  1.52s/it, loss=6.7327, lr=5.26e-04]Step  1280/5000 | Loss: 6.6075 | LR: 5.26e-04
Training:  26%|██████████████████████████████▋                                                                                        | 1290/5000 [33:24<1:33:59,  1.52s/it, loss=6.4267, lr=5.25e-04]Step  1290/5000 | Loss: 6.5489 | LR: 5.25e-04
Training:  26%|██████████████████████████████▉                                                                                        | 1300/5000 [33:39<1:32:52,  1.51s/it, loss=6.6697, lr=5.24e-04]Step  1300/5000 | Loss: 6.5106 | LR: 5.24e-04
Training:  26%|███████████████████████████████▏                                                                                       | 1310/5000 [33:54<1:33:15,  1.52s/it, loss=7.1386, lr=5.23e-04]Step  1310/5000 | Loss: 6.4812 | LR: 5.23e-04
Training:  26%|███████████████████████████████▍                                                                                       | 1320/5000 [34:10<1:33:42,  1.53s/it, loss=6.7825, lr=5.22e-04]Step  1320/5000 | Loss: 6.5127 | LR: 5.22e-04
Training:  27%|███████████████████████████████▋                                                                                       | 1330/5000 [34:25<1:32:57,  1.52s/it, loss=6.8205, lr=5.20e-04]Step  1330/5000 | Loss: 6.4418 | LR: 5.20e-04
Training:  27%|███████████████████████████████▉                                                                                       | 1340/5000 [34:40<1:32:43,  1.52s/it, loss=6.1033, lr=5.19e-04]Step  1340/5000 | Loss: 6.6609 | LR: 5.19e-04
Training:  27%|████████████████████████████████▏                                                                                      | 1350/5000 [34:56<1:39:27,  1.63s/it, loss=6.1602, lr=5.18e-04]Step  1350/5000 | Loss: 6.3423 | LR: 5.18e-04
Training:  27%|████████████████████████████████▎                                                                                      | 1360/5000 [35:11<1:31:45,  1.51s/it, loss=6.5356, lr=5.17e-04]Step  1360/5000 | Loss: 6.5310 | LR: 5.17e-04
Training:  27%|████████████████████████████████▌                                                                                      | 1370/5000 [35:26<1:30:10,  1.49s/it, loss=6.6336, lr=5.15e-04]Step  1370/5000 | Loss: 6.5054 | LR: 5.15e-04
Training:  28%|████████████████████████████████▊                                                                                      | 1380/5000 [35:41<1:29:44,  1.49s/it, loss=6.4277, lr=5.14e-04]Step  1380/5000 | Loss: 6.6168 | LR: 5.14e-04
Training:  28%|█████████████████████████████████                                                                                      | 1390/5000 [35:56<1:29:16,  1.48s/it, loss=6.9095, lr=5.13e-04]Step  1390/5000 | Loss: 6.7106 | LR: 5.13e-04
Training:  28%|█████████████████████████████████▎                                                                                     | 1400/5000 [36:11<1:35:01,  1.58s/it, loss=6.8623, lr=5.12e-04]Step  1400/5000 | Loss: 6.5430 | LR: 5.12e-04
Training:  28%|█████████████████████████████████▌                                                                                     | 1410/5000 [36:27<1:30:44,  1.52s/it, loss=7.0196, lr=5.10e-04]Step  1410/5000 | Loss: 6.5780 | LR: 5.10e-04
Training:  28%|█████████████████████████████████▊                                                                                     | 1420/5000 [36:42<1:29:48,  1.51s/it, loss=6.5631, lr=5.09e-04]Step  1420/5000 | Loss: 6.4346 | LR: 5.09e-04
Training:  29%|██████████████████████████████████                                                                                     | 1430/5000 [36:57<1:29:36,  1.51s/it, loss=6.5651, lr=5.08e-04]Step  1430/5000 | Loss: 6.5555 | LR: 5.08e-04
Training:  29%|██████████████████████████████████▎                                                                                    | 1440/5000 [37:12<1:28:45,  1.50s/it, loss=6.4069, lr=5.06e-04]Step  1440/5000 | Loss: 6.5357 | LR: 5.06e-04
Training:  29%|██████████████████████████████████▌                                                                                    | 1450/5000 [37:27<1:28:42,  1.50s/it, loss=6.8739, lr=5.05e-04]Step  1450/5000 | Loss: 6.6380 | LR: 5.05e-04
Training:  29%|██████████████████████████████████▋                                                                                    | 1460/5000 [37:42<1:28:25,  1.50s/it, loss=6.2476, lr=5.04e-04]Step  1460/5000 | Loss: 6.4955 | LR: 5.04e-04
Training:  29%|██████████████████████████████████▉                                                                                    | 1470/5000 [37:57<1:27:49,  1.49s/it, loss=7.1198, lr=5.02e-04]Step  1470/5000 | Loss: 6.5002 | LR: 5.02e-04
Training:  30%|███████████████████████████████████▏                                                                                   | 1480/5000 [38:12<1:31:58,  1.57s/it, loss=6.2755, lr=5.01e-04]Step  1480/5000 | Loss: 6.5161 | LR: 5.01e-04
Training:  30%|███████████████████████████████████▍                                                                                   | 1490/5000 [38:28<1:28:50,  1.52s/it, loss=5.9970, lr=5.00e-04]Step  1490/5000 | Loss: 6.4432 | LR: 5.00e-04
Training:  30%|███████████████████████████████████▋                                                                                   | 1500/5000 [38:43<1:27:37,  1.50s/it, loss=6.4164, lr=4.98e-04]Step  1500/5000 | Loss: 6.5677 | LR: 4.98e-04

✓ Checkpoint saved: checkpoints/checkpoint_step_1500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 1500:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The  is

 and
That
?
,, as to
,
:
 the
 thee
. had
 that and
.
 youWhatU Lu
 my
:
ard,
B def,EL
.

:IO
- my:!
 never


 the w

 infant sirIO
 sense
: it of

, heaven
:

Let.



 me d







 toUCENT

 Angel,
.


.
 of,;
Ty did:
 and
 in

 your.

,IO say
; assurance Had
: did:

 w,;. '



Prompt: 'In '
Output: In  and,.io
ital

 of

 captives my.IOIO

 matter:.How


 her breathed:


 that esteem,


 for's to
, m

, no
;IO
, make the
. be
:,

:
,

,
, is

?
 so


Sign have:

 slack
 if
;



.I
 you.
,.


 placesio:IO
O
:,
 his the



 if
 chargedio how as,'
,!Be husband: we: the
?

And

 you
:
:


Prompt: 'To '
Output: To 

 wandering Thus

,,

 theD

 you have
 with,

IO this.,

.
,
 the,.uit:;
 he thy


 thee
 it
 the
.
IO have, and, you
' is





 the


 the go
 each

 sirThat
.
,io
;Tio

. moves

 comes,
.


's

 a and I
 kn


:,
, to

 the and but

 content




 say

:.?
,
 a:
,IO him., yourH



Prompt: 'A '
Output: A 
 I, it
,

 of

 sir
 is
 one aretle

.
 she

 be



And find
, that
And
 ofK:



:




-
IO




 and

 thy
 it are,
,,! the

. ' daughterH: Sp. with

 and,IO ad
 have
 I, so
:.ing


 we.

'


 thatior
,
,


 for

 sir
I

,
 you:'s
 who
st
ens to here
:

,,:

's

--------------------------------------------------------------------------------

--------------------------------------------------------------------------------

Training:  30%|███████████████████████████████████▉                                                                                   | 1510/5000 [39:14<1:39:05,  1.70s/it, loss=6.1366, lr=4.97e-04]Step  1510/5000 | Loss: 6.5894 | LR: 4.97e-04
Training:  30%|████████████████████████████████████▏                                                                                  | 1520/5000 [39:29<1:27:58,  1.52s/it, loss=6.2187, lr=4.96e-04]Step  1520/5000 | Loss: 6.3352 | LR: 4.96e-04
Training:  31%|████████████████████████████████████▍                                                                                  | 1530/5000 [39:44<1:27:10,  1.51s/it, loss=6.3804, lr=4.94e-04]Step  1530/5000 | Loss: 6.5952 | LR: 4.94e-04
Training:  31%|████████████████████████████████████▋                                                                                  | 1540/5000 [39:59<1:27:07,  1.51s/it, loss=6.6398, lr=4.93e-04]Step  1540/5000 | Loss: 6.5326 | LR: 4.93e-04
Training:  31%|████████████████████████████████████▉                                                                                  | 1550/5000 [40:15<1:29:23,  1.55s/it, loss=6.8979, lr=4.91e-04]Step  1550/5000 | Loss: 6.6912 | LR: 4.91e-04
Training:  31%|█████████████████████████████████████▏                                                                                 | 1560/5000 [40:30<1:27:57,  1.53s/it, loss=6.3132, lr=4.90e-04]Step  1560/5000 | Loss: 6.6317 | LR: 4.90e-04
Training:  31%|█████████████████████████████████████▎                                                                                 | 1570/5000 [40:46<1:26:17,  1.51s/it, loss=6.2619, lr=4.89e-04]Step  1570/5000 | Loss: 6.5819 | LR: 4.89e-04
Training:  32%|█████████████████████████████████████▌                                                                                 | 1580/5000 [41:01<1:29:13,  1.57s/it, loss=6.2566, lr=4.87e-04]Step  1580/5000 | Loss: 6.4904 | LR: 4.87e-04
Training:  32%|█████████████████████████████████████▊                                                                                 | 1590/5000 [41:17<1:32:07,  1.62s/it, loss=6.2147, lr=4.86e-04]Step  1590/5000 | Loss: 6.5520 | LR: 4.86e-04
Training:  32%|██████████████████████████████████████                                                                                 | 1600/5000 [41:33<1:26:40,  1.53s/it, loss=6.2651, lr=4.84e-04]Step  1600/5000 | Loss: 6.4900 | LR: 4.84e-04
Training:  32%|██████████████████████████████████████▎                                                                                | 1610/5000 [41:48<1:25:06,  1.51s/it, loss=6.8017, lr=4.83e-04]Step  1610/5000 | Loss: 6.5657 | LR: 4.83e-04
Training:  32%|██████████████████████████████████████▌                                                                                | 1620/5000 [42:03<1:29:14,  1.58s/it, loss=6.4509, lr=4.82e-04]Step  1620/5000 | Loss: 6.6291 | LR: 4.82e-04
Training:  33%|██████████████████████████████████████▊                                                                                | 1630/5000 [42:19<1:26:06,  1.53s/it, loss=6.5093, lr=4.80e-04]Step  1630/5000 | Loss: 6.4898 | LR: 4.80e-04
Training:  33%|███████████████████████████████████████                                                                                | 1640/5000 [42:34<1:26:45,  1.55s/it, loss=6.6966, lr=4.79e-04]Step  1640/5000 | Loss: 6.5403 | LR: 4.79e-04
Training:  33%|███████████████████████████████████████▎                                                                               | 1650/5000 [42:49<1:24:11,  1.51s/it, loss=5.8531, lr=4.77e-04]Step  1650/5000 | Loss: 6.5219 | LR: 4.77e-04
Training:  33%|███████████████████████████████████████▌                                                                               | 1660/5000 [43:05<1:24:39,  1.52s/it, loss=6.9746, lr=4.76e-04]Step  1660/5000 | Loss: 6.3840 | LR: 4.76e-04
Training:  33%|███████████████████████████████████████▋                                                                               | 1670/5000 [43:20<1:23:22,  1.50s/it, loss=6.2421, lr=4.74e-04]Step  1670/5000 | Loss: 6.7247 | LR: 4.74e-04
Training:  34%|███████████████████████████████████████▉                                                                               | 1680/5000 [43:35<1:22:30,  1.49s/it, loss=5.8876, lr=4.73e-04]Step  1680/5000 | Loss: 6.4705 | LR: 4.73e-04
Training:  34%|████████████████████████████████████████▏                                                                              | 1690/5000 [43:50<1:22:15,  1.49s/it, loss=6.6752, lr=4.71e-04]Step  1690/5000 | Loss: 6.4578 | LR: 4.71e-04
Training:  34%|████████████████████████████████████████▍                                                                              | 1700/5000 [44:05<1:22:01,  1.49s/it, loss=6.4090, lr=4.70e-04]Step  1700/5000 | Loss: 6.5659 | LR: 4.70e-04
Training:  34%|████████████████████████████████████████▋                                                                              | 1710/5000 [44:20<1:23:15,  1.52s/it, loss=6.3704, lr=4.68e-04]Step  1710/5000 | Loss: 6.5808 | LR: 4.68e-04
Training:  34%|████████████████████████████████████████▉                                                                              | 1720/5000 [44:35<1:23:18,  1.52s/it, loss=6.3957, lr=4.67e-04]Step  1720/5000 | Loss: 6.7199 | LR: 4.67e-04
Training:  35%|█████████████████████████████████████████▏                                                                             | 1730/5000 [44:51<1:29:12,  1.64s/it, loss=6.9037, lr=4.65e-04]Step  1730/5000 | Loss: 6.5738 | LR: 4.65e-04
Training:  35%|█████████████████████████████████████████▍                                                                             | 1740/5000 [45:06<1:23:19,  1.53s/it, loss=6.6945, lr=4.64e-04]Step  1740/5000 | Loss: 6.6351 | LR: 4.64e-04
Training:  35%|█████████████████████████████████████████▋                                                                             | 1750/5000 [45:21<1:21:27,  1.50s/it, loss=6.6415, lr=4.62e-04]Step  1750/5000 | Loss: 6.4950 | LR: 4.62e-04
Training:  35%|█████████████████████████████████████████▉                                                                             | 1760/5000 [45:36<1:20:43,  1.49s/it, loss=6.8431, lr=4.61e-04]Step  1760/5000 | Loss: 6.5504 | LR: 4.61e-04
Training:  35%|██████████████████████████████████████████▏                                                                            | 1770/5000 [45:51<1:21:03,  1.51s/it, loss=6.6173, lr=4.59e-04]Step  1770/5000 | Loss: 6.4844 | LR: 4.59e-04
Training:  36%|██████████████████████████████████████████▎                                                                            | 1780/5000 [46:08<1:33:27,  1.74s/it, loss=7.7173, lr=4.58e-04]Step  1780/5000 | Loss: 6.6505 | LR: 4.58e-04
Training:  36%|██████████████████████████████████████████▌                                                                            | 1790/5000 [46:24<1:21:48,  1.53s/it, loss=6.6906, lr=4.56e-04]Step  1790/5000 | Loss: 6.5643 | LR: 4.56e-04
Training:  36%|██████████████████████████████████████████▊                                                                            | 1800/5000 [46:39<1:21:03,  1.52s/it, loss=6.4611, lr=4.55e-04]Step  1800/5000 | Loss: 6.5441 | LR: 4.55e-04
Training:  36%|███████████████████████████████████████████                                                                            | 1810/5000 [46:54<1:19:59,  1.50s/it, loss=6.7194, lr=4.53e-04]Step  1810/5000 | Loss: 6.5248 | LR: 4.53e-04
Training:  36%|███████████████████████████████████████████▎                                                                           | 1820/5000 [47:09<1:19:58,  1.51s/it, loss=6.5448, lr=4.52e-04]Step  1820/5000 | Loss: 6.5580 | LR: 4.52e-04
Training:  37%|███████████████████████████████████████████▌                                                                           | 1830/5000 [47:25<1:20:02,  1.51s/it, loss=6.3902, lr=4.50e-04]Step  1830/5000 | Loss: 6.4761 | LR: 4.50e-04
Training:  37%|███████████████████████████████████████████▊                                                                           | 1840/5000 [47:40<1:19:25,  1.51s/it, loss=6.1919, lr=4.49e-04]Step  1840/5000 | Loss: 6.6923 | LR: 4.49e-04
Training:  37%|████████████████████████████████████████████                                                                           | 1850/5000 [47:55<1:19:27,  1.51s/it, loss=6.8402, lr=4.47e-04]Step  1850/5000 | Loss: 6.3767 | LR: 4.47e-04
Training:  37%|████████████████████████████████████████████▎                                                                          | 1860/5000 [48:10<1:18:59,  1.51s/it, loss=6.7033, lr=4.46e-04]Step  1860/5000 | Loss: 6.5585 | LR: 4.46e-04
Training:  37%|████████████████████████████████████████████▌                                                                          | 1870/5000 [48:25<1:18:23,  1.50s/it, loss=7.0064, lr=4.44e-04]Step  1870/5000 | Loss: 6.5236 | LR: 4.44e-04
Training:  38%|████████████████████████████████████████████▋                                                                          | 1880/5000 [48:40<1:18:43,  1.51s/it, loss=6.8789, lr=4.42e-04]Step  1880/5000 | Loss: 6.6664 | LR: 4.42e-04
Training:  38%|████████████████████████████████████████████▉                                                                          | 1890/5000 [48:55<1:18:05,  1.51s/it, loss=6.5978, lr=4.41e-04]Step  1890/5000 | Loss: 6.7337 | LR: 4.41e-04
Training:  38%|█████████████████████████████████████████████▏                                                                         | 1900/5000 [49:11<1:20:43,  1.56s/it, loss=6.4843, lr=4.39e-04]Step  1900/5000 | Loss: 6.5761 | LR: 4.39e-04
Training:  38%|█████████████████████████████████████████████▍                                                                         | 1910/5000 [49:26<1:22:59,  1.61s/it, loss=6.4021, lr=4.38e-04]Step  1910/5000 | Loss: 6.5917 | LR: 4.38e-04
Training:  38%|█████████████████████████████████████████████▋                                                                         | 1920/5000 [49:42<1:20:08,  1.56s/it, loss=6.5034, lr=4.36e-04]Step  1920/5000 | Loss: 6.4603 | LR: 4.36e-04
Training:  39%|█████████████████████████████████████████████▉                                                                         | 1930/5000 [49:57<1:19:47,  1.56s/it, loss=6.3706, lr=4.35e-04]Step  1930/5000 | Loss: 6.5740 | LR: 4.35e-04
Training:  39%|██████████████████████████████████████████████▏                                                                        | 1940/5000 [50:14<1:22:16,  1.61s/it, loss=6.4318, lr=4.33e-04]Step  1940/5000 | Loss: 6.5644 | LR: 4.33e-04
Training:  39%|██████████████████████████████████████████████▍                                                                        | 1950/5000 [50:34<1:48:44,  2.14s/it, loss=6.3583, lr=4.31e-04]Step  1950/5000 | Loss: 6.6576 | LR: 4.31e-04
Training:  39%|██████████████████████████████████████████████▋                                                                        | 1960/5000 [50:51<1:28:49,  1.75s/it, loss=6.2527, lr=4.30e-04]Step  1960/5000 | Loss: 6.5411 | LR: 4.30e-04
Training:  39%|██████████████████████████████████████████████▉                                                                        | 1970/5000 [51:08<1:26:35,  1.71s/it, loss=6.4850, lr=4.28e-04]Step  1970/5000 | Loss: 6.5465 | LR: 4.28e-04
Training:  40%|███████████████████████████████████████████████                                                                        | 1980/5000 [51:26<1:26:53,  1.73s/it, loss=6.2950, lr=4.26e-04]Step  1980/5000 | Loss: 6.5347 | LR: 4.26e-04
Training:  40%|███████████████████████████████████████████████▎                                                                       | 1990/5000 [51:44<1:30:37,  1.81s/it, loss=6.3560, lr=4.25e-04]Step  1990/5000 | Loss: 6.4735 | LR: 4.25e-04
Training:  40%|███████████████████████████████████████████████▌                                                                       | 2000/5000 [52:03<1:27:41,  1.75s/it, loss=6.8093, lr=4.23e-04]Step  2000/5000 | Loss: 6.6208 | LR: 4.23e-04

✓ Checkpoint saved: checkpoints/checkpoint_step_2000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 2000:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The , thou of
 that IIO save

.
 to sup to,

, your
IO

. this,



 do

 the ',
 but: at,: on:,
,IO what father::

,IO
:
,
 this
.:, here;,T have thou will
,.ATo's the
io
 the
.

:


:
 I,
IO
 no



And
 soul
',A.:
:;



;
This
,:


 of
; in
Your


!
 in
. say
 that, music that

Prompt: 'In '
Output: In  and
,
But
 in

KE sir

, you


? my:IO





: thy for
,
 Pol in, waves to..;,


 will




, and
,'ll,,Come, you

-.
,
,


,

;
 but that

C my


IOlike toion
,IO
 her a
;
IO

's
:!;,;



,
 if

 thee asEL in

 have
,,

-IO I,That. do't the
 for! the?': your;,

Prompt: 'To '
Output: To  shall
, I:su

 square.
 and be me,.IO:

 thee you,
 of

.

, the
,
engesbred
 the
 his



I. thee the! I
io she

 and
, to grief the


, you a


. their own with:

 not
IO shall



IO'dHe

 the
::::
?
, and

 willI my.

 thee of what. be:

 thou it my?
.


T.
 out, eng

 you:,
.

And:

., hath


Prompt: 'A '
Output: A  the,



 can
: I
,
.


in.

,,:, and run




IO

 w

,

Which

 gentle crow

 slain by'
AB mean
.
:


And
,, go my fetchook:LA. beA:

, to


: must
?
 you

AN



 thy:
; manage for,

 to., how
 is


:LA


 counts

 falcon that

 so
,: likeIO mine'd
 ' on
 my to

,
,!IO:



--------------------------------------------------------------------------------

Training:  40%|███████████████████████████████████████████████▊                                                                       | 2010/5000 [52:37<1:34:36,  1.90s/it, loss=6.3943, lr=4.22e-04]Step  2010/5000 | Loss: 6.6061 | LR: 4.22e-04
Training:  40%|████████████████████████████████████████████████                                                                       | 2020/5000 [52:55<1:27:56,  1.77s/it, loss=6.8861, lr=4.20e-04]Step  2020/5000 | Loss: 6.3793 | LR: 4.20e-04
Training:  41%|████████████████████████████████████████████████▎                                                                      | 2030/5000 [53:12<1:26:58,  1.76s/it, loss=6.6648, lr=4.18e-04]Step  2030/5000 | Loss: 6.6193 | LR: 4.18e-04
Training:  41%|████████████████████████████████████████████████▌                                                                      | 2040/5000 [53:30<1:27:29,  1.77s/it, loss=6.4413, lr=4.17e-04]Step  2040/5000 | Loss: 6.5563 | LR: 4.17e-04
Training:  41%|████████████████████████████████████████████████▊                                                                      | 2050/5000 [53:50<1:50:56,  2.26s/it, loss=6.6186, lr=4.15e-04]Step  2050/5000 | Loss: 6.7364 | LR: 4.15e-04
Training:  41%|█████████████████████████████████████████████████                                                                      | 2060/5000 [54:08<1:23:58,  1.71s/it, loss=6.4759, lr=4.13e-04]Step  2060/5000 | Loss: 6.6448 | LR: 4.13e-04
Training:  41%|█████████████████████████████████████████████████▎                                                                     | 2070/5000 [54:28<1:34:53,  1.94s/it, loss=7.3651, lr=4.12e-04]Step  2070/5000 | Loss: 6.6165 | LR: 4.12e-04
Training:  42%|█████████████████████████████████████████████████▌                                                                     | 2080/5000 [54:44<1:22:06,  1.69s/it, loss=6.1762, lr=4.10e-04]Step  2080/5000 | Loss: 6.5165 | LR: 4.10e-04
Training:  42%|█████████████████████████████████████████████████▋                                                                     | 2090/5000 [55:01<1:21:38,  1.68s/it, loss=6.8075, lr=4.08e-04]Step  2090/5000 | Loss: 6.5719 | LR: 4.08e-04
Training:  42%|█████████████████████████████████████████████████▉                                                                     | 2100/5000 [55:18<1:21:34,  1.69s/it, loss=6.1304, lr=4.07e-04]Step  2100/5000 | Loss: 6.5199 | LR: 4.07e-04
Training:  42%|██████████████████████████████████████████████████▏                                                                    | 2110/5000 [55:36<1:25:16,  1.77s/it, loss=6.7366, lr=4.05e-04]Step  2110/5000 | Loss: 6.6030 | LR: 4.05e-04
Training:  42%|██████████████████████████████████████████████████▍                                                                    | 2120/5000 [55:53<1:21:27,  1.70s/it, loss=6.6739, lr=4.03e-04]Step  2120/5000 | Loss: 6.6522 | LR: 4.03e-04
Training:  43%|██████████████████████████████████████████████████▋                                                                    | 2130/5000 [56:13<1:41:07,  2.11s/it, loss=6.3534, lr=4.02e-04]Step  2130/5000 | Loss: 6.5359 | LR: 4.02e-04
Training:  43%|██████████████████████████████████████████████████▉                                                                    | 2140/5000 [56:32<1:28:12,  1.85s/it, loss=5.8249, lr=4.00e-04]Step  2140/5000 | Loss: 6.5729 | LR: 4.00e-04
Training:  43%|███████████████████████████████████████████████████▏                                                                   | 2150/5000 [56:51<1:30:27,  1.90s/it, loss=6.6091, lr=3.98e-04]Step  2150/5000 | Loss: 6.5947 | LR: 3.98e-04
Training:  43%|███████████████████████████████████████████████████▍                                                                   | 2160/5000 [57:08<1:19:22,  1.68s/it, loss=6.6152, lr=3.97e-04]Step  2160/5000 | Loss: 6.4153 | LR: 3.97e-04
Training:  43%|███████████████████████████████████████████████████▋                                                                   | 2170/5000 [57:25<1:19:32,  1.69s/it, loss=6.7975, lr=3.95e-04]Step  2170/5000 | Loss: 6.7497 | LR: 3.95e-04
Training:  44%|███████████████████████████████████████████████████▉                                                                   | 2180/5000 [57:44<1:25:51,  1.83s/it, loss=6.8148, lr=3.93e-04]Step  2180/5000 | Loss: 6.4951 | LR: 3.93e-04
Training:  44%|████████████████████████████████████████████████████                                                                   | 2190/5000 [58:01<1:19:34,  1.70s/it, loss=7.2290, lr=3.92e-04]Step  2190/5000 | Loss: 6.5201 | LR: 3.92e-04
Training:  44%|████████████████████████████████████████████████████▎                                                                  | 2200/5000 [58:19<1:24:48,  1.82s/it, loss=6.4196, lr=3.90e-04]Step  2200/5000 | Loss: 6.5571 | LR: 3.90e-04
Training:  44%|████████████████████████████████████████████████████▌                                                                  | 2210/5000 [58:36<1:18:53,  1.70s/it, loss=6.9474, lr=3.88e-04]Step  2210/5000 | Loss: 6.6397 | LR: 3.88e-04
Training:  44%|████████████████████████████████████████████████████▊                                                                  | 2220/5000 [58:56<1:33:04,  2.01s/it, loss=6.6907, lr=3.87e-04]Step  2220/5000 | Loss: 6.7531 | LR: 3.87e-04
Training:  45%|█████████████████████████████████████████████████████                                                                  | 2230/5000 [59:13<1:18:20,  1.70s/it, loss=6.9430, lr=3.85e-04]Step  2230/5000 | Loss: 6.6257 | LR: 3.85e-04
Training:  45%|█████████████████████████████████████████████████████▎                                                                 | 2240/5000 [59:31<1:32:25,  2.01s/it, loss=6.6809, lr=3.83e-04]Step  2240/5000 | Loss: 6.6572 | LR: 3.83e-04
Training:  45%|█████████████████████████████████████████████████████▌                                                                 | 2250/5000 [59:48<1:18:15,  1.71s/it, loss=6.2851, lr=3.82e-04]Step  2250/5000 | Loss: 6.5332 | LR: 3.82e-04
Training:  45%|████████████████████████████████████████████████████▉                                                                | 2260/5000 [1:00:05<1:20:47,  1.77s/it, loss=6.3156, lr=3.80e-04]Step  2260/5000 | Loss: 6.5515 | LR: 3.80e-04
Training:  45%|█████████████████████████████████████████████████████                                                                | 2270/5000 [1:00:23<1:18:31,  1.73s/it, loss=6.8342, lr=3.78e-04]Step  2270/5000 | Loss: 6.5454 | LR: 3.78e-04
Training:  46%|█████████████████████████████████████████████████████▎                                                               | 2280/5000 [1:00:41<1:18:39,  1.74s/it, loss=7.3334, lr=3.77e-04]Step  2280/5000 | Loss: 6.6937 | LR: 3.77e-04
Training:  46%|█████████████████████████████████████████████████████▌                                                               | 2290/5000 [1:00:59<1:18:26,  1.74s/it, loss=6.1671, lr=3.75e-04]Step  2290/5000 | Loss: 6.6143 | LR: 3.75e-04
Training:  46%|█████████████████████████████████████████████████████▊                                                               | 2300/5000 [1:01:16<1:17:19,  1.72s/it, loss=6.6138, lr=3.73e-04]Step  2300/5000 | Loss: 6.5813 | LR: 3.73e-04
Training:  46%|██████████████████████████████████████████████████████                                                               | 2310/5000 [1:01:33<1:16:14,  1.70s/it, loss=6.7378, lr=3.71e-04]Step  2310/5000 | Loss: 6.5988 | LR: 3.71e-04
Training:  46%|██████████████████████████████████████████████████████▎                                                              | 2320/5000 [1:01:50<1:15:01,  1.68s/it, loss=6.3042, lr=3.70e-04]Step  2320/5000 | Loss: 6.5726 | LR: 3.70e-04
Training:  47%|██████████████████████████████████████████████████████▌                                                              | 2330/5000 [1:02:07<1:15:37,  1.70s/it, loss=7.4855, lr=3.68e-04]Step  2330/5000 | Loss: 6.5361 | LR: 3.68e-04
Training:  47%|██████████████████████████████████████████████████████▊                                                              | 2340/5000 [1:02:24<1:17:22,  1.75s/it, loss=7.1749, lr=3.66e-04]Step  2340/5000 | Loss: 6.7277 | LR: 3.66e-04
Training:  47%|██████████████████████████████████████████████████████▉                                                              | 2350/5000 [1:02:42<1:17:49,  1.76s/it, loss=6.8135, lr=3.65e-04]Step  2350/5000 | Loss: 6.4110 | LR: 3.65e-04
Training:  47%|███████████████████████████████████████████████████████▏                                                             | 2360/5000 [1:03:00<1:17:55,  1.77s/it, loss=7.0077, lr=3.63e-04]Step  2360/5000 | Loss: 6.6188 | LR: 3.63e-04
Training:  47%|███████████████████████████████████████████████████████▍                                                             | 2370/5000 [1:03:18<1:28:46,  2.03s/it, loss=6.2278, lr=3.61e-04]Step  2370/5000 | Loss: 6.5284 | LR: 3.61e-04
Training:  48%|███████████████████████████████████████████████████████▋                                                             | 2380/5000 [1:03:35<1:14:08,  1.70s/it, loss=6.6631, lr=3.59e-04]Step  2380/5000 | Loss: 6.7277 | LR: 3.59e-04
Training:  48%|███████████████████████████████████████████████████████▉                                                             | 2390/5000 [1:03:52<1:14:01,  1.70s/it, loss=7.2803, lr=3.58e-04]Step  2390/5000 | Loss: 6.7658 | LR: 3.58e-04
Training:  48%|████████████████████████████████████████████████████████▏                                                            | 2400/5000 [1:04:09<1:13:10,  1.69s/it, loss=8.1289, lr=3.56e-04]Step  2400/5000 | Loss: 6.6534 | LR: 3.56e-04
Training:  48%|████████████████████████████████████████████████████████▍                                                            | 2410/5000 [1:04:26<1:12:37,  1.68s/it, loss=6.1757, lr=3.54e-04]Step  2410/5000 | Loss: 6.6021 | LR: 3.54e-04
Training:  48%|████████████████████████████████████████████████████████▋                                                            | 2420/5000 [1:04:44<1:16:19,  1.77s/it, loss=6.8638, lr=3.52e-04]Step  2420/5000 | Loss: 6.5235 | LR: 3.52e-04
Training:  49%|████████████████████████████████████████████████████████▊                                                            | 2430/5000 [1:05:02<1:20:38,  1.88s/it, loss=6.5228, lr=3.51e-04]Step  2430/5000 | Loss: 6.5931 | LR: 3.51e-04
Training:  49%|█████████████████████████████████████████████████████████                                                            | 2440/5000 [1:05:19<1:12:16,  1.69s/it, loss=6.3684, lr=3.49e-04]Step  2440/5000 | Loss: 6.6184 | LR: 3.49e-04
Training:  49%|█████████████████████████████████████████████████████████▎                                                           | 2450/5000 [1:05:37<1:16:49,  1.81s/it, loss=6.5130, lr=3.47e-04]Step  2450/5000 | Loss: 6.7150 | LR: 3.47e-04
Training:  49%|█████████████████████████████████████████████████████████▌                                                           | 2460/5000 [1:05:53<1:04:50,  1.53s/it, loss=6.7035, lr=3.46e-04]Step  2460/5000 | Loss: 6.6071 | LR: 3.46e-04
Training:  49%|█████████████████████████████████████████████████████████▊                                                           | 2470/5000 [1:06:08<1:03:51,  1.51s/it, loss=6.8038, lr=3.44e-04]Step  2470/5000 | Loss: 6.6055 | LR: 3.44e-04
Training:  50%|██████████████████████████████████████████████████████████                                                           | 2480/5000 [1:06:24<1:09:27,  1.65s/it, loss=6.4794, lr=3.42e-04]Step  2480/5000 | Loss: 6.5813 | LR: 3.42e-04
Training:  50%|██████████████████████████████████████████████████████████▎                                                          | 2490/5000 [1:06:40<1:06:09,  1.58s/it, loss=6.3082, lr=3.40e-04]Step  2490/5000 | Loss: 6.5161 | LR: 3.40e-04
Training:  50%|██████████████████████████████████████████████████████████▌                                                          | 2500/5000 [1:06:55<1:02:55,  1.51s/it, loss=6.7502, lr=3.39e-04]Step  2500/5000 | Loss: 6.7252 | LR: 3.39e-04

✓ Checkpoint saved: checkpoints/checkpoint_step_2500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 2500:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The 


. se thouI


,

:
and:ComeIO

IO am replied,:

.


.
:

 you, the,:;.
 may the,
,
H
',

.::lyFar.AttsIO you you for
's
,
 is: how



IOinc
is
 the

,


.



IO



 not and
,
 good
 comingAnd:


 thou

 the:.:P to to, I
!
IOIO that


.'



 and

 thing in the:

Prompt: 'In '
Output: In 

:
;
 hisJ as
 you,
 '
,

merIN.

 utter and of



 let the

 reconciled born, it
:
, who

Was
H the
 of:
 to
AndB
,Not and

And
'd

!



.

, soelt

, what

,

,



 herIO not
 is.? is's

 well the
 other,:






, is
,':
; any

 it
,
 of
 heels: of

I
 have


::

:

Prompt: 'To '
Output: To 
 cal.,
 please: the you,.

:B
's your!,
 come
And
 cry

. sir

 in:,,;

 his
:?. her the
.
And, charged
 a

 the, council




 not that,
 this, the's
,

B
 and




 of
 you:IO death:
: a




UL!,

 to

.:,
And
.


 God

 did with,fold so
.

 our,IO, you spotted. all spoke

T
 never:,


 that of

Prompt: 'A '
Output: A KE





H;IO this?
 she is
 as to.:And



 downio neverIO


 and,

No,
 is
!:
 you
:
,
:

 how no
',, come- and,,
What:IO to and,
 kn,,
,
:

,I is
 of
 the supp

 how from

:

,:.:?, not



;IO
 of,


 tail:I his
 the's and

 you
 thee,



 I
: hands

 atWhat
, it
 in
.

--------------------------------------------------------------------------------

Training:  50%|██████████████████████████████████████████████████████████▋                                                          | 2510/5000 [1:07:27<1:11:20,  1.72s/it, loss=6.4214, lr=3.37e-04]Step  2510/5000 | Loss: 6.6362 | LR: 3.37e-04
Training:  50%|██████████████████████████████████████████████████████████▉                                                          | 2520/5000 [1:07:42<1:02:32,  1.51s/it, loss=6.5330, lr=3.35e-04]Step  2520/5000 | Loss: 6.4397 | LR: 3.35e-04
Training:  51%|███████████████████████████████████████████████████████████▏                                                         | 2530/5000 [1:07:57<1:01:51,  1.50s/it, loss=6.1740, lr=3.33e-04]Step  2530/5000 | Loss: 6.6517 | LR: 3.33e-04
Training:  51%|███████████████████████████████████████████████████████████▍                                                         | 2540/5000 [1:08:12<1:02:54,  1.53s/it, loss=6.7260, lr=3.32e-04]Step  2540/5000 | Loss: 6.6009 | LR: 3.32e-04
Training:  51%|███████████████████████████████████████████████████████████▋                                                         | 2550/5000 [1:08:27<1:01:32,  1.51s/it, loss=7.2733, lr=3.30e-04]Step  2550/5000 | Loss: 6.8090 | LR: 3.30e-04
Training:  51%|███████████████████████████████████████████████████████████▉                                                         | 2560/5000 [1:08:44<1:08:14,  1.68s/it, loss=6.7883, lr=3.28e-04]Step  2560/5000 | Loss: 6.6968 | LR: 3.28e-04
Training:  51%|████████████████████████████████████████████████████████████▏                                                        | 2570/5000 [1:08:59<1:02:40,  1.55s/it, loss=6.5595, lr=3.27e-04]Step  2570/5000 | Loss: 6.6823 | LR: 3.27e-04
Training:  52%|████████████████████████████████████████████████████████████▎                                                        | 2580/5000 [1:09:15<1:02:19,  1.55s/it, loss=6.7974, lr=3.25e-04]Step  2580/5000 | Loss: 6.5524 | LR: 3.25e-04
Training:  52%|████████████████████████████████████████████████████████████▌                                                        | 2590/5000 [1:09:30<1:02:28,  1.56s/it, loss=6.3083, lr=3.23e-04]Step  2590/5000 | Loss: 6.6303 | LR: 3.23e-04
Training:  52%|████████████████████████████████████████████████████████████▊                                                        | 2600/5000 [1:09:47<1:04:40,  1.62s/it, loss=6.3849, lr=3.21e-04]Step  2600/5000 | Loss: 6.5391 | LR: 3.21e-04
Training:  52%|█████████████████████████████████████████████████████████████                                                        | 2610/5000 [1:10:03<1:03:54,  1.60s/it, loss=7.0079, lr=3.20e-04]Step  2610/5000 | Loss: 6.6590 | LR: 3.20e-04
Training:  52%|█████████████████████████████████████████████████████████████▎                                                       | 2620/5000 [1:10:18<1:00:05,  1.51s/it, loss=6.3355, lr=3.18e-04]Step  2620/5000 | Loss: 6.7218 | LR: 3.18e-04
Training:  53%|██████████████████████████████████████████████████████████████▌                                                        | 2630/5000 [1:10:33<59:27,  1.51s/it, loss=6.7839, lr=3.16e-04]Step  2630/5000 | Loss: 6.5973 | LR: 3.16e-04
Training:  53%|██████████████████████████████████████████████████████████████▊                                                        | 2640/5000 [1:10:48<59:07,  1.50s/it, loss=7.8781, lr=3.14e-04]Step  2640/5000 | Loss: 6.6408 | LR: 3.14e-04
Training:  53%|███████████████████████████████████████████████████████████████                                                        | 2650/5000 [1:11:03<59:53,  1.53s/it, loss=6.7470, lr=3.13e-04]Step  2650/5000 | Loss: 6.6488 | LR: 3.13e-04
Training:  53%|███████████████████████████████████████████████████████████████▎                                                       | 2660/5000 [1:11:18<58:35,  1.50s/it, loss=6.7399, lr=3.11e-04]Step  2660/5000 | Loss: 6.4883 | LR: 3.11e-04
Training:  53%|███████████████████████████████████████████████████████████████▌                                                       | 2670/5000 [1:11:33<58:24,  1.50s/it, loss=6.0622, lr=3.09e-04]Step  2670/5000 | Loss: 6.8303 | LR: 3.09e-04
Training:  54%|███████████████████████████████████████████████████████████████▊                                                       | 2680/5000 [1:11:48<58:06,  1.50s/it, loss=6.0938, lr=3.08e-04]Step  2680/5000 | Loss: 6.5277 | LR: 3.08e-04
Training:  54%|████████████████████████████████████████████████████████████████                                                       | 2690/5000 [1:12:04<58:15,  1.51s/it, loss=6.7376, lr=3.06e-04]Step  2690/5000 | Loss: 6.5695 | LR: 3.06e-04
Training:  54%|████████████████████████████████████████████████████████████████▎                                                      | 2700/5000 [1:12:19<58:36,  1.53s/it, loss=6.7306, lr=3.04e-04]Step  2700/5000 | Loss: 6.5738 | LR: 3.04e-04
Training:  54%|████████████████████████████████████████████████████████████████▍                                                      | 2710/5000 [1:12:34<57:46,  1.51s/it, loss=7.1990, lr=3.02e-04]Step  2710/5000 | Loss: 6.6991 | LR: 3.02e-04
Training:  54%|███████████████████████████████████████████████████████████████▋                                                     | 2720/5000 [1:12:50<1:01:12,  1.61s/it, loss=6.8453, lr=3.01e-04]Step  2720/5000 | Loss: 6.8076 | LR: 3.01e-04
Training:  55%|████████████████████████████████████████████████████████████████▉                                                      | 2730/5000 [1:13:06<58:04,  1.53s/it, loss=7.3054, lr=2.99e-04]Step  2730/5000 | Loss: 6.6921 | LR: 2.99e-04
Training:  55%|█████████████████████████████████████████████████████████████████▏                                                     | 2740/5000 [1:13:21<56:25,  1.50s/it, loss=6.6000, lr=2.97e-04]Step  2740/5000 | Loss: 6.7023 | LR: 2.97e-04
Training:  55%|█████████████████████████████████████████████████████████████████▍                                                     | 2750/5000 [1:13:36<58:54,  1.57s/it, loss=6.1909, lr=2.95e-04]Step  2750/5000 | Loss: 6.5723 | LR: 2.95e-04
Training:  55%|█████████████████████████████████████████████████████████████████▋                                                     | 2760/5000 [1:13:51<56:42,  1.52s/it, loss=6.4149, lr=2.94e-04]Step  2760/5000 | Loss: 6.5726 | LR: 2.94e-04
Training:  55%|█████████████████████████████████████████████████████████████████▉                                                     | 2770/5000 [1:14:07<56:03,  1.51s/it, loss=7.1137, lr=2.92e-04]Step  2770/5000 | Loss: 6.5981 | LR: 2.92e-04
Training:  56%|██████████████████████████████████████████████████████████████████▏                                                    | 2780/5000 [1:14:22<55:55,  1.51s/it, loss=6.8356, lr=2.90e-04]Step  2780/5000 | Loss: 6.7539 | LR: 2.90e-04
Training:  56%|██████████████████████████████████████████████████████████████████▍                                                    | 2790/5000 [1:14:37<58:04,  1.58s/it, loss=6.7623, lr=2.89e-04]Step  2790/5000 | Loss: 6.6815 | LR: 2.89e-04
Training:  56%|██████████████████████████████████████████████████████████████████▋                                                    | 2800/5000 [1:14:53<55:44,  1.52s/it, loss=7.0659, lr=2.87e-04]Step  2800/5000 | Loss: 6.6541 | LR: 2.87e-04
Training:  56%|██████████████████████████████████████████████████████████████████▉                                                    | 2810/5000 [1:15:08<55:15,  1.51s/it, loss=7.4613, lr=2.85e-04]Step  2810/5000 | Loss: 6.6512 | LR: 2.85e-04
Training:  56%|███████████████████████████████████████████████████████████████████                                                    | 2820/5000 [1:15:23<55:03,  1.52s/it, loss=6.1232, lr=2.83e-04]Step  2820/5000 | Loss: 6.6099 | LR: 2.83e-04
Training:  57%|███████████████████████████████████████████████████████████████████▎                                                   | 2830/5000 [1:15:38<54:14,  1.50s/it, loss=6.6501, lr=2.82e-04]Step  2830/5000 | Loss: 6.6168 | LR: 2.82e-04
Training:  57%|███████████████████████████████████████████████████████████████████▌                                                   | 2840/5000 [1:15:53<54:03,  1.50s/it, loss=6.5365, lr=2.80e-04]Step  2840/5000 | Loss: 6.7712 | LR: 2.80e-04
Training:  57%|███████████████████████████████████████████████████████████████████▊                                                   | 2850/5000 [1:16:08<53:49,  1.50s/it, loss=5.8615, lr=2.78e-04]Step  2850/5000 | Loss: 6.4508 | LR: 2.78e-04
Training:  57%|████████████████████████████████████████████████████████████████████                                                   | 2860/5000 [1:16:23<53:11,  1.49s/it, loss=6.8732, lr=2.77e-04]Step  2860/5000 | Loss: 6.6712 | LR: 2.77e-04
Training:  57%|████████████████████████████████████████████████████████████████████▎                                                  | 2870/5000 [1:16:38<53:27,  1.51s/it, loss=6.3834, lr=2.75e-04]Step  2870/5000 | Loss: 6.5449 | LR: 2.75e-04
Training:  58%|████████████████████████████████████████████████████████████████████▌                                                  | 2880/5000 [1:16:53<53:29,  1.51s/it, loss=6.7126, lr=2.73e-04]Step  2880/5000 | Loss: 6.7967 | LR: 2.73e-04
Training:  58%|████████████████████████████████████████████████████████████████████▊                                                  | 2890/5000 [1:17:08<52:29,  1.49s/it, loss=6.5829, lr=2.72e-04]Step  2890/5000 | Loss: 6.8161 | LR: 2.72e-04
Training:  58%|█████████████████████████████████████████████████████████████████████                                                  | 2900/5000 [1:17:24<57:28,  1.64s/it, loss=6.9368, lr=2.70e-04]Step  2900/5000 | Loss: 6.7279 | LR: 2.70e-04
Training:  58%|█████████████████████████████████████████████████████████████████████▎                                                 | 2910/5000 [1:17:39<52:38,  1.51s/it, loss=6.2854, lr=2.68e-04]Step  2910/5000 | Loss: 6.6226 | LR: 2.68e-04
Training:  58%|█████████████████████████████████████████████████████████████████████▍                                                 | 2920/5000 [1:17:54<52:08,  1.50s/it, loss=6.8470, lr=2.67e-04]Step  2920/5000 | Loss: 6.5797 | LR: 2.67e-04
Training:  59%|█████████████████████████████████████████████████████████████████████▋                                                 | 2930/5000 [1:18:09<51:56,  1.51s/it, loss=6.5719, lr=2.65e-04]Step  2930/5000 | Loss: 6.6112 | LR: 2.65e-04
Training:  59%|█████████████████████████████████████████████████████████████████████▉                                                 | 2940/5000 [1:18:24<51:39,  1.50s/it, loss=6.1255, lr=2.63e-04]Step  2940/5000 | Loss: 6.6609 | LR: 2.63e-04
Training:  59%|██████████████████████████████████████████████████████████████████████▏                                                | 2950/5000 [1:18:39<51:25,  1.51s/it, loss=7.0363, lr=2.62e-04]Step  2950/5000 | Loss: 6.7742 | LR: 2.62e-04
Training:  59%|██████████████████████████████████████████████████████████████████████▍                                                | 2960/5000 [1:18:55<51:48,  1.52s/it, loss=6.9419, lr=2.60e-04]Step  2960/5000 | Loss: 6.6780 | LR: 2.60e-04
Training:  59%|██████████████████████████████████████████████████████████████████████▋                                                | 2970/5000 [1:19:10<51:49,  1.53s/it, loss=7.0933, lr=2.58e-04]Step  2970/5000 | Loss: 6.6582 | LR: 2.58e-04
Training:  60%|██████████████████████████████████████████████████████████████████████▉                                                | 2980/5000 [1:19:25<52:54,  1.57s/it, loss=6.5176, lr=2.57e-04]Step  2980/5000 | Loss: 6.6316 | LR: 2.57e-04
Training:  60%|███████████████████████████████████████████████████████████████████████▏                                               | 2990/5000 [1:19:41<51:16,  1.53s/it, loss=6.4452, lr=2.55e-04]Step  2990/5000 | Loss: 6.5592 | LR: 2.55e-04
Training:  60%|███████████████████████████████████████████████████████████████████████▍                                               | 3000/5000 [1:19:56<50:22,  1.51s/it, loss=6.2875, lr=2.53e-04]Step  3000/5000 | Loss: 6.7940 | LR: 2.53e-04

✓ Checkpoint saved: checkpoints/checkpoint_step_3000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 3000:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The 
 to
 myst





 it: it.
, at
thy
 you:
 LA almost not

:

,..
leaints you the,

 a,

AB. brother

.
,


 you,?:.
 some:
Th it and you winters I
 for,U.IO


 a
 tongue




!,
,:

 with me and since
Why,
g?

 and not
T, my,

 theAnd.:
ening

,

B
,
:

 a the is tell.


,


 toH

Prompt: 'In '
Output: In 
 you sworn

 the forth
 the
.



 pray:
 be
,
;

,
.
ENT:


 will,

, have

 rather:
,.? notI a,,.:
 to

,:

:

 in to not and.
 w

,:
: when the,
 to? me the
:
.,,
. are the



 be than:,
.withT,
.

 the,
I of
NA thee the,:
 isender
EL

, and
,IO:, me,
 woman
 thousand his,

,

Prompt: 'To '
Output: To 


IOrow
,.
'll,





 to to


 we

?
, the vig,
.
:
 of
,
?,

You I
;



 in to toTh.
:


:
 to is;
 such
 cold
,
ol
 mine my; here
 all

.







 and, from, to not


 and


 some
'd say
 you


::



,,;


 than I,
.

,

IO he the
 to,

 first's,



Prompt: 'A '
Output: A  not




 the cont
 be on
 the
Think
.



.

's a andIO
IO: weper


 the. at
.
:;,

,,,

::.

:tis forward
 to
 thou


,. the
: tell:
 to:
 Y,
 me's
:.
 the: the
.



,
 to not



And her

 the



.
 that

. have

C

IO
:
IO,'stis

 shall
, that..



:





--------------------------------------------------------------------------------
Training:  60%|███████████████████████████████████████████████████████████████████████▋                                               | 3010/5000 [1:20:27<56:37,  1.71s/it, loss=6.4282, lr=2.52e-04]Step  3010/5000 | Loss: 6.6573 | LR: 2.52e-04
Training:  60%|███████████████████████████████████████████████████████████████████████▉                                               | 3020/5000 [1:20:42<49:35,  1.50s/it, loss=7.3132, lr=2.50e-04]Step  3020/5000 | Loss: 6.5231 | LR: 2.50e-04
Training:  61%|██████████████████████████████████████████████████████████████████████▉                                              | 3030/5000 [1:21:56<5:59:51, 10.96s/it, loss=6.3060, lr=2.48e-04]Step  3030/5000 | Loss: 6.6500 | LR: 2.48e-04
Training:  61%|███████████████████████████████████████████████████████████████████████▏                                             | 3040/5000 [1:24:16<8:43:35, 16.03s/it, loss=6.6763, lr=2.47e-04]Step  3040/5000 | Loss: 6.6341 | LR: 2.47e-04
Training:  61%|███████████████████████████████████████████████████████████████████████▎                                             | 3050/5000 [1:26:36<7:16:29, 13.43s/it, loss=6.4714, lr=2.45e-04]Step  3050/5000 | Loss: 6.8587 | LR: 2.45e-04
Training:  61%|██████████████████████████████████████████████████████████████████████▉                                             | 3060/5000 [1:29:13<10:47:22, 20.02s/it, loss=6.4670, lr=2.43e-04]Step  3060/5000 | Loss: 6.7273 | LR: 2.43e-04
Training:  61%|███████████████████████████████████████████████████████████████████████▊                                             | 3070/5000 [1:31:04<6:03:43, 11.31s/it, loss=7.0227, lr=2.42e-04]Step  3070/5000 | Loss: 6.7730 | LR: 2.42e-04
Training:  62%|████████████████████████████████████████████████████████████████████████                                             | 3080/5000 [1:33:03<7:14:23, 13.57s/it, loss=6.6861, lr=2.40e-04]Step  3080/5000 | Loss: 6.6062 | LR: 2.40e-04
Training:  62%|████████████████████████████████████████████████████████████████████████▎                                            | 3090/5000 [1:35:51<8:02:29, 15.16s/it, loss=6.9168, lr=2.38e-04]Step  3090/5000 | Loss: 6.6403 | LR: 2.38e-04
Training:  62%|████████████████████████████████████████████████████████████████████████▌                                            | 3100/5000 [1:37:43<5:54:51, 11.21s/it, loss=7.0694, lr=2.37e-04]Step  3100/5000 | Loss: 6.5704 | LR: 2.37e-04
Training:  62%|████████████████████████████████████████████████████████████████████████▊                                            | 3110/5000 [1:40:11<7:41:48, 14.66s/it, loss=6.8124, lr=2.35e-04]Step  3110/5000 | Loss: 6.6958 | LR: 2.35e-04
Training:  62%|█████████████████████████████████████████████████████████████████████████                                            | 3120/5000 [1:41:27<2:08:41,  4.11s/it, loss=7.6948, lr=2.34e-04]Step  3120/5000 | Loss: 6.7883 | LR: 2.34e-04
Training:  63%|██████████████████████████████████████████████████████████████████████████▍                                            | 3130/5000 [1:41:43<50:15,  1.61s/it, loss=6.9590, lr=2.32e-04]Step  3130/5000 | Loss: 6.6547 | LR: 2.32e-04
Training:  63%|██████████████████████████████████████████████████████████████████████████▋                                            | 3140/5000 [1:41:59<49:01,  1.58s/it, loss=6.2278, lr=2.30e-04]Step  3140/5000 | Loss: 6.6773 | LR: 2.30e-04
Training:  63%|██████████████████████████████████████████████████████████████████████████▉                                            | 3150/5000 [1:42:14<46:31,  1.51s/it, loss=6.1387, lr=2.29e-04]Step  3150/5000 | Loss: 6.7224 | LR: 2.29e-04
Training:  63%|███████████████████████████████████████████████████████████████████████████▏                                           | 3160/5000 [1:42:29<45:47,  1.49s/it, loss=7.1790, lr=2.27e-04]Step  3160/5000 | Loss: 6.5649 | LR: 2.27e-04
Training:  63%|███████████████████████████████████████████████████████████████████████████▍                                           | 3170/5000 [1:42:45<49:07,  1.61s/it, loss=6.2742, lr=2.25e-04]Step  3170/5000 | Loss: 6.8622 | LR: 2.25e-04
Training:  64%|███████████████████████████████████████████████████████████████████████████▋                                           | 3180/5000 [1:43:00<45:34,  1.50s/it, loss=6.8925, lr=2.24e-04]Step  3180/5000 | Loss: 6.5525 | LR: 2.24e-04
Training:  64%|███████████████████████████████████████████████████████████████████████████▉                                           | 3190/5000 [1:43:15<45:12,  1.50s/it, loss=6.8268, lr=2.22e-04]Step  3190/5000 | Loss: 6.6227 | LR: 2.22e-04
Training:  64%|████████████████████████████████████████████████████████████████████████████▏                                          | 3200/5000 [1:43:30<45:04,  1.50s/it, loss=6.6852, lr=2.21e-04]Step  3200/5000 | Loss: 6.5726 | LR: 2.21e-04
Training:  64%|████████████████████████████████████████████████████████████████████████████▍                                          | 3210/5000 [1:43:45<45:00,  1.51s/it, loss=6.8506, lr=2.19e-04]Step  3210/5000 | Loss: 6.7539 | LR: 2.19e-04
Training:  64%|████████████████████████████████████████████████████████████████████████████▋                                          | 3220/5000 [1:44:00<44:50,  1.51s/it, loss=6.3976, lr=2.18e-04]Step  3220/5000 | Loss: 6.8631 | LR: 2.18e-04
Training:  65%|████████████████████████████████████████████████████████████████████████████▊                                          | 3230/5000 [1:44:15<44:06,  1.50s/it, loss=6.0717, lr=2.16e-04]Step  3230/5000 | Loss: 6.7461 | LR: 2.16e-04
Training:  65%|█████████████████████████████████████████████████████████████████████████████                                          | 3240/5000 [1:44:30<43:49,  1.49s/it, loss=6.7387, lr=2.14e-04]Step  3240/5000 | Loss: 6.7441 | LR: 2.14e-04
Training:  65%|█████████████████████████████████████████████████████████████████████████████▎                                         | 3250/5000 [1:44:45<43:58,  1.51s/it, loss=6.8739, lr=2.13e-04]Step  3250/5000 | Loss: 6.6116 | LR: 2.13e-04
Training:  65%|█████████████████████████████████████████████████████████████████████████████▌                                         | 3260/5000 [1:45:01<44:34,  1.54s/it, loss=6.7617, lr=2.11e-04]Step  3260/5000 | Loss: 6.6098 | LR: 2.11e-04
Training:  65%|█████████████████████████████████████████████████████████████████████████████▊                                         | 3270/5000 [1:45:16<43:48,  1.52s/it, loss=8.1348, lr=2.10e-04]Step  3270/5000 | Loss: 6.6347 | LR: 2.10e-04
Training:  66%|██████████████████████████████████████████████████████████████████████████████                                         | 3280/5000 [1:45:31<42:58,  1.50s/it, loss=6.5143, lr=2.08e-04]Step  3280/5000 | Loss: 6.7999 | LR: 2.08e-04
Training:  66%|██████████████████████████████████████████████████████████████████████████████▎                                        | 3290/5000 [1:45:46<42:30,  1.49s/it, loss=6.1988, lr=2.07e-04]Step  3290/5000 | Loss: 6.7349 | LR: 2.07e-04
Training:  66%|██████████████████████████████████████████████████████████████████████████████▌                                        | 3300/5000 [1:46:01<42:27,  1.50s/it, loss=6.0605, lr=2.05e-04]Step  3300/5000 | Loss: 6.7026 | LR: 2.05e-04
Training:  66%|██████████████████████████████████████████████████████████████████████████████▊                                        | 3310/5000 [1:46:16<42:36,  1.51s/it, loss=6.2361, lr=2.04e-04]Step  3310/5000 | Loss: 6.7011 | LR: 2.04e-04
Training:  66%|███████████████████████████████████████████████████████████████████████████████                                        | 3320/5000 [1:46:32<42:49,  1.53s/it, loss=6.4799, lr=2.02e-04]Step  3320/5000 | Loss: 6.6461 | LR: 2.02e-04
Training:  67%|███████████████████████████████████████████████████████████████████████████████▎                                       | 3330/5000 [1:46:47<41:49,  1.50s/it, loss=6.7727, lr=2.01e-04]Step  3330/5000 | Loss: 6.6936 | LR: 2.01e-04
Training:  67%|███████████████████████████████████████████████████████████████████████████████▍                                       | 3340/5000 [1:47:02<41:45,  1.51s/it, loss=6.7864, lr=1.99e-04]Step  3340/5000 | Loss: 6.8146 | LR: 1.99e-04
Training:  67%|███████████████████████████████████████████████████████████████████████████████▋                                       | 3350/5000 [1:47:18<45:06,  1.64s/it, loss=6.1228, lr=1.98e-04]Step  3350/5000 | Loss: 6.4749 | LR: 1.98e-04
Training:  67%|███████████████████████████████████████████████████████████████████████████████▉                                       | 3360/5000 [1:47:33<43:00,  1.57s/it, loss=6.7743, lr=1.96e-04]Step  3360/5000 | Loss: 6.7019 | LR: 1.96e-04
Training:  67%|████████████████████████████████████████████████████████████████████████████████▏                                      | 3370/5000 [1:47:50<43:51,  1.61s/it, loss=6.8082, lr=1.95e-04]Step  3370/5000 | Loss: 6.5788 | LR: 1.95e-04
Training:  68%|████████████████████████████████████████████████████████████████████████████████▍                                      | 3380/5000 [1:48:05<43:26,  1.61s/it, loss=7.1848, lr=1.93e-04]Step  3380/5000 | Loss: 6.8618 | LR: 1.93e-04
Training:  68%|████████████████████████████████████████████████████████████████████████████████▋                                      | 3390/5000 [1:48:20<39:59,  1.49s/it, loss=6.7666, lr=1.92e-04]Step  3390/5000 | Loss: 6.8399 | LR: 1.92e-04
Training:  68%|████████████████████████████████████████████████████████████████████████████████▉                                      | 3400/5000 [1:48:35<39:36,  1.49s/it, loss=6.0502, lr=1.90e-04]Step  3400/5000 | Loss: 6.7641 | LR: 1.90e-04
Training:  68%|█████████████████████████████████████████████████████████████████████████████████▏                                     | 3410/5000 [1:48:50<39:29,  1.49s/it, loss=6.2348, lr=1.89e-04]Step  3410/5000 | Loss: 6.6562 | LR: 1.89e-04
Training:  68%|█████████████████████████████████████████████████████████████████████████████████▍                                     | 3420/5000 [1:49:05<39:09,  1.49s/it, loss=6.9773, lr=1.87e-04]Step  3420/5000 | Loss: 6.6371 | LR: 1.87e-04
Training:  69%|█████████████████████████████████████████████████████████████████████████████████▋                                     | 3430/5000 [1:49:19<38:54,  1.49s/it, loss=6.3590, lr=1.86e-04]Step  3430/5000 | Loss: 6.6211 | LR: 1.86e-04
Training:  69%|█████████████████████████████████████████████████████████████████████████████████▊                                     | 3440/5000 [1:49:34<38:44,  1.49s/it, loss=6.7688, lr=1.84e-04]Step  3440/5000 | Loss: 6.7110 | LR: 1.84e-04
Training:  69%|██████████████████████████████████████████████████████████████████████████████████                                     | 3450/5000 [1:49:50<40:39,  1.57s/it, loss=6.3616, lr=1.83e-04]Step  3450/5000 | Loss: 6.8210 | LR: 1.83e-04
Training:  69%|██████████████████████████████████████████████████████████████████████████████████▎                                    | 3460/5000 [1:50:05<38:48,  1.51s/it, loss=6.2256, lr=1.81e-04]Step  3460/5000 | Loss: 6.6996 | LR: 1.81e-04
Training:  69%|██████████████████████████████████████████████████████████████████████████████████▌                                    | 3470/5000 [1:50:20<39:53,  1.56s/it, loss=6.9007, lr=1.80e-04]Step  3470/5000 | Loss: 6.7308 | LR: 1.80e-04
Training:  70%|██████████████████████████████████████████████████████████████████████████████████▊                                    | 3480/5000 [1:50:36<38:10,  1.51s/it, loss=7.3173, lr=1.78e-04]Step  3480/5000 | Loss: 6.6783 | LR: 1.78e-04
Training:  70%|███████████████████████████████████████████████████████████████████████████████████                                    | 3490/5000 [1:50:51<37:52,  1.50s/it, loss=6.4928, lr=1.77e-04]Step  3490/5000 | Loss: 6.5972 | LR: 1.77e-04
Training:  70%|███████████████████████████████████████████████████████████████████████████████████▎                                   | 3500/5000 [1:51:07<39:15,  1.57s/it, loss=6.9258, lr=1.76e-04]Step  3500/5000 | Loss: 6.8575 | LR: 1.76e-04

✓ Checkpoint saved: checkpoints/checkpoint_step_3500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 3500:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The .
 it


.

,.,,.thood of of am
. comfort thee
 that
 him,.

 pl
 passage

 my,

 the your as.

:
,'ll state
.
,
,
; is is.EN

, comes
 not it

 privately them' is



, that
,.!

;
 let
. troubled; said thee, well
 me

,

AB
 well

 one

,,
 will

t thatthat:.
.,: and


 of how:And
US the?
 he

':
 my
.

Prompt: 'In '
Output: In  that
 his
 a--
: of

's:
.
 you

,IO,. you


 the
 O
:,, tame.

 it,
 the
 thee;L
 house
 you

 the

:
 to

And

ilt it rap,


,:

 daughter this

, knowought
IO


 me
 flatIO
'd
 father
 you
IO and



 my and;And,
 and you

And
. a

,
:
's

:
 seized,

't the,First:
,
 been.
 his,
:,:


Prompt: 'To '
Output: To ,;
 husbands,




 so two all
 this heRA I:
,

,

 man
 and
 have.,
,?



 for

B, in
. might
 father you, my her
 and for


. consumed
?:



;

 you
 thee:


 and

!,


,


. you,IO.
 not
.



:IO


?



 you


 you:No
,



!D the
: to,unt
 cup,..


,
 does
, be

Prompt: 'A '
Output: A ,


 the as:,
 hope

.

: in
:IO


?
?
,,,. as: noon


 tell and
,, her

y
!:

,
,
 to the

.:
 be all
,HIO


:
 is

, the




y
 anded
;! so

 well
 common
T N
 all,And

 will
 friends with,
 theUC;,

 you not

. you? wife
 the do




 thousand't.
-N

 to
 thery
Where all:


--------------------------------------------------------------------------------

Training:  70%|███████████████████████████████████████████████████████████████████████████████████▌                                   | 3510/5000 [1:51:38<42:33,  1.71s/it, loss=6.1481, lr=1.74e-04]Step  3510/5000 | Loss: 6.6861 | LR: 1.74e-04
Training:  70%|███████████████████████████████████████████████████████████████████████████████████▊                                   | 3520/5000 [1:51:53<38:32,  1.56s/it, loss=6.5061, lr=1.73e-04]Step  3520/5000 | Loss: 6.5963 | LR: 1.73e-04
Training:  71%|████████████████████████████████████████████████████████████████████████████████████                                   | 3530/5000 [1:52:09<37:30,  1.53s/it, loss=6.4564, lr=1.71e-04]Step  3530/5000 | Loss: 6.6340 | LR: 1.71e-04
Training:  71%|████████████████████████████████████████████████████████████████████████████████████▎                                  | 3540/5000 [1:52:24<36:34,  1.50s/it, loss=6.7003, lr=1.70e-04]Step  3540/5000 | Loss: 6.6646 | LR: 1.70e-04
Training:  71%|████████████████████████████████████████████████████████████████████████████████████▍                                  | 3550/5000 [1:52:39<35:54,  1.49s/it, loss=7.1702, lr=1.69e-04]Step  3550/5000 | Loss: 6.9231 | LR: 1.69e-04
Training:  71%|████████████████████████████████████████████████████████████████████████████████████▋                                  | 3560/5000 [1:52:54<35:32,  1.48s/it, loss=6.3551, lr=1.67e-04]Step  3560/5000 | Loss: 6.7420 | LR: 1.67e-04
Training:  71%|████████████████████████████████████████████████████████████████████████████████████▉                                  | 3570/5000 [1:53:09<35:42,  1.50s/it, loss=6.5060, lr=1.66e-04]Step  3570/5000 | Loss: 6.8211 | LR: 1.66e-04
Training:  72%|█████████████████████████████████████████████████████████████████████████████████████▏                                 | 3580/5000 [1:53:24<35:17,  1.49s/it, loss=6.5633, lr=1.64e-04]Step  3580/5000 | Loss: 6.6591 | LR: 1.64e-04
Training:  72%|█████████████████████████████████████████████████████████████████████████████████████▍                                 | 3590/5000 [1:53:39<35:36,  1.51s/it, loss=7.0946, lr=1.63e-04]Step  3590/5000 | Loss: 6.6493 | LR: 1.63e-04
Training:  72%|█████████████████████████████████████████████████████████████████████████████████████▋                                 | 3600/5000 [1:53:54<35:14,  1.51s/it, loss=6.4184, lr=1.62e-04]Step  3600/5000 | Loss: 6.6009 | LR: 1.62e-04
Training:  72%|█████████████████████████████████████████████████████████████████████████████████████▉                                 | 3610/5000 [1:54:09<35:47,  1.54s/it, loss=6.8449, lr=1.60e-04]Step  3610/5000 | Loss: 6.7158 | LR: 1.60e-04
Training:  72%|██████████████████████████████████████████████████████████████████████████████████████▏                                | 3620/5000 [1:54:24<34:52,  1.52s/it, loss=7.4995, lr=1.59e-04]Step  3620/5000 | Loss: 6.8729 | LR: 1.59e-04
Training:  73%|██████████████████████████████████████████████████████████████████████████████████████▍                                | 3630/5000 [1:54:39<34:05,  1.49s/it, loss=6.6862, lr=1.58e-04]Step  3630/5000 | Loss: 6.6788 | LR: 1.58e-04
Training:  73%|██████████████████████████████████████████████████████████████████████████████████████▋                                | 3640/5000 [1:54:54<33:50,  1.49s/it, loss=6.7021, lr=1.56e-04]Step  3640/5000 | Loss: 6.7298 | LR: 1.56e-04
Training:  73%|██████████████████████████████████████████████████████████████████████████████████████▊                                | 3650/5000 [1:55:09<33:31,  1.49s/it, loss=6.0971, lr=1.55e-04]Step  3650/5000 | Loss: 6.7517 | LR: 1.55e-04
Training:  73%|███████████████████████████████████████████████████████████████████████████████████████                                | 3660/5000 [1:55:24<33:15,  1.49s/it, loss=7.1889, lr=1.54e-04]Step  3660/5000 | Loss: 6.6231 | LR: 1.54e-04
Training:  73%|███████████████████████████████████████████████████████████████████████████████████████▎                               | 3670/5000 [1:55:39<34:00,  1.53s/it, loss=7.7666, lr=1.52e-04]Step  3670/5000 | Loss: 6.9048 | LR: 1.52e-04
Training:  74%|███████████████████████████████████████████████████████████████████████████████████████▌                               | 3680/5000 [1:55:54<33:14,  1.51s/it, loss=6.1350, lr=1.51e-04]Step  3680/5000 | Loss: 6.5764 | LR: 1.51e-04
Training:  74%|███████████████████████████████████████████████████████████████████████████████████████▊                               | 3690/5000 [1:56:09<32:48,  1.50s/it, loss=6.4920, lr=1.50e-04]Step  3690/5000 | Loss: 6.6524 | LR: 1.50e-04
Training:  74%|████████████████████████████████████████████████████████████████████████████████████████                               | 3700/5000 [1:56:24<32:30,  1.50s/it, loss=6.2494, lr=1.48e-04]Step  3700/5000 | Loss: 6.5708 | LR: 1.48e-04
Training:  74%|████████████████████████████████████████████████████████████████████████████████████████▎                              | 3710/5000 [1:56:39<32:31,  1.51s/it, loss=6.2418, lr=1.47e-04]Step  3710/5000 | Loss: 6.7951 | LR: 1.47e-04
Training:  74%|████████████████████████████████████████████████████████████████████████████████████████▌                              | 3720/5000 [1:56:55<32:05,  1.50s/it, loss=7.3518, lr=1.46e-04]Step  3720/5000 | Loss: 6.9282 | LR: 1.46e-04
Training:  75%|████████████████████████████████████████████████████████████████████████████████████████▊                              | 3730/5000 [1:57:10<31:53,  1.51s/it, loss=6.4055, lr=1.45e-04]Step  3730/5000 | Loss: 6.7654 | LR: 1.45e-04
Training:  75%|█████████████████████████████████████████████████████████████████████████████████████████                              | 3740/5000 [1:57:25<31:09,  1.48s/it, loss=6.2500, lr=1.43e-04]Step  3740/5000 | Loss: 6.7800 | LR: 1.43e-04
Training:  75%|█████████████████████████████████████████████████████████████████████████████████████████▎                             | 3750/5000 [1:57:39<31:08,  1.49s/it, loss=6.6948, lr=1.42e-04]Step  3750/5000 | Loss: 6.6315 | LR: 1.42e-04
Training:  75%|█████████████████████████████████████████████████████████████████████████████████████████▍                             | 3760/5000 [1:57:55<31:04,  1.50s/it, loss=6.6411, lr=1.41e-04]Step  3760/5000 | Loss: 6.6570 | LR: 1.41e-04
Training:  75%|█████████████████████████████████████████████████████████████████████████████████████████▋                             | 3770/5000 [1:58:10<31:13,  1.52s/it, loss=7.0968, lr=1.40e-04]Step  3770/5000 | Loss: 6.6684 | LR: 1.40e-04
Training:  76%|█████████████████████████████████████████████████████████████████████████████████████████▉                             | 3780/5000 [1:58:25<30:38,  1.51s/it, loss=7.1700, lr=1.38e-04]Step  3780/5000 | Loss: 6.8361 | LR: 1.38e-04
Training:  76%|██████████████████████████████████████████████████████████████████████████████████████████▏                            | 3790/5000 [1:58:40<30:04,  1.49s/it, loss=7.3619, lr=1.37e-04]Step  3790/5000 | Loss: 6.7773 | LR: 1.37e-04
Training:  76%|██████████████████████████████████████████████████████████████████████████████████████████▍                            | 3800/5000 [1:58:55<29:54,  1.50s/it, loss=6.7778, lr=1.36e-04]Step  3800/5000 | Loss: 6.7263 | LR: 1.36e-04
Training:  76%|██████████████████████████████████████████████████████████████████████████████████████████▋                            | 3810/5000 [1:59:10<29:48,  1.50s/it, loss=7.8478, lr=1.35e-04]Step  3810/5000 | Loss: 6.7391 | LR: 1.35e-04
Training:  76%|██████████████████████████████████████████████████████████████████████████████████████████▉                            | 3820/5000 [1:59:25<29:29,  1.50s/it, loss=6.8120, lr=1.34e-04]Step  3820/5000 | Loss: 6.6819 | LR: 1.34e-04
Training:  77%|███████████████████████████████████████████████████████████████████████████████████████████▏                           | 3830/5000 [1:59:40<29:18,  1.50s/it, loss=8.2036, lr=1.32e-04]Step  3830/5000 | Loss: 6.7526 | LR: 1.32e-04
Training:  77%|███████████████████████████████████████████████████████████████████████████████████████████▍                           | 3840/5000 [1:59:55<29:40,  1.53s/it, loss=6.8758, lr=1.31e-04]Step  3840/5000 | Loss: 6.8153 | LR: 1.31e-04
Training:  77%|███████████████████████████████████████████████████████████████████████████████████████████▋                           | 3850/5000 [2:00:11<28:58,  1.51s/it, loss=7.0224, lr=1.30e-04]Step  3850/5000 | Loss: 6.5288 | LR: 1.30e-04
Training:  77%|███████████████████████████████████████████████████████████████████████████████████████████▊                           | 3860/5000 [2:00:26<28:13,  1.49s/it, loss=5.9109, lr=1.29e-04]Step  3860/5000 | Loss: 6.6933 | LR: 1.29e-04
Training:  77%|████████████████████████████████████████████████████████████████████████████████████████████                           | 3870/5000 [2:00:40<27:59,  1.49s/it, loss=6.8146, lr=1.28e-04]Step  3870/5000 | Loss: 6.6050 | LR: 1.28e-04
Training:  78%|████████████████████████████████████████████████████████████████████████████████████████████▎                          | 3880/5000 [2:00:55<27:42,  1.48s/it, loss=6.8448, lr=1.27e-04]Step  3880/5000 | Loss: 6.9104 | LR: 1.27e-04
Training:  78%|████████████████████████████████████████████████████████████████████████████████████████████▌                          | 3890/5000 [2:01:10<27:29,  1.49s/it, loss=6.6723, lr=1.26e-04]Step  3890/5000 | Loss: 6.8760 | LR: 1.26e-04
Training:  78%|████████████████████████████████████████████████████████████████████████████████████████████▊                          | 3900/5000 [2:01:25<27:13,  1.48s/it, loss=6.7581, lr=1.24e-04]Step  3900/5000 | Loss: 6.8025 | LR: 1.24e-04
Training:  78%|█████████████████████████████████████████████████████████████████████████████████████████████                          | 3910/5000 [2:01:40<27:28,  1.51s/it, loss=6.1672, lr=1.23e-04]Step  3910/5000 | Loss: 6.6618 | LR: 1.23e-04
Training:  78%|█████████████████████████████████████████████████████████████████████████████████████████████▎                         | 3920/5000 [2:01:55<27:01,  1.50s/it, loss=7.0911, lr=1.22e-04]Step  3920/5000 | Loss: 6.7028 | LR: 1.22e-04
Training:  79%|█████████████████████████████████████████████████████████████████████████████████████████████▌                         | 3930/5000 [2:02:10<26:46,  1.50s/it, loss=6.3643, lr=1.21e-04]Step  3930/5000 | Loss: 6.6250 | LR: 1.21e-04
Training:  79%|█████████████████████████████████████████████████████████████████████████████████████████████▊                         | 3940/5000 [2:02:25<26:26,  1.50s/it, loss=6.6863, lr=1.20e-04]Step  3940/5000 | Loss: 6.7410 | LR: 1.20e-04
Training:  79%|██████████████████████████████████████████████████████████████████████████████████████████████                         | 3950/5000 [2:02:40<26:01,  1.49s/it, loss=6.8294, lr=1.19e-04]Step  3950/5000 | Loss: 6.8580 | LR: 1.19e-04
Training:  79%|██████████████████████████████████████████████████████████████████████████████████████████████▏                        | 3960/5000 [2:02:55<26:25,  1.52s/it, loss=7.2162, lr=1.18e-04]Step  3960/5000 | Loss: 6.7307 | LR: 1.18e-04
Training:  79%|██████████████████████████████████████████████████████████████████████████████████████████████▍                        | 3970/5000 [2:03:10<25:47,  1.50s/it, loss=7.0750, lr=1.17e-04]Step  3970/5000 | Loss: 6.7824 | LR: 1.17e-04
Training:  80%|██████████████████████████████████████████████████████████████████████████████████████████████▋                        | 3980/5000 [2:03:25<26:06,  1.54s/it, loss=6.7396, lr=1.16e-04]Step  3980/5000 | Loss: 6.7055 | LR: 1.16e-04
Training:  80%|██████████████████████████████████████████████████████████████████████████████████████████████▉                        | 3990/5000 [2:03:41<25:30,  1.52s/it, loss=5.9446, lr=1.15e-04]Step  3990/5000 | Loss: 6.6405 | LR: 1.15e-04
Training:  80%|███████████████████████████████████████████████████████████████████████████████████████████████▏                       | 4000/5000 [2:03:56<25:17,  1.52s/it, loss=6.1888, lr=1.14e-04]Step  4000/5000 | Loss: 6.9123 | LR: 1.14e-04

✓ Checkpoint saved: checkpoints/checkpoint_step_4000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 4000:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The  in

:All

!And





: brings


:

 and
 your
 I the: falcon





.


. than


 best:,:
:

 of,
 you
.


 I
 Serv sur
:
:.
,:, thee
.: my

;?,: for see
?B and it

 to
: pains man

 of

,,

:,I this,,,:


 to the




 par
 a.,,
:,
 thou, she advanced
 to,IO

 them,

Prompt: 'In '
Output: In -
,

gers:
As or
 take that

 but
 me,
 have
:

. so

,.: my?,
,, to



:

:




:

,
, me. the
 have to
 you

,,

,
, if of



:
AR

What



Th nost be


.,: with
: me
,

, did
,Then of cont,






.

:,
..
NAnd
 if he
, in do
,
 me.
 is:


Prompt: 'To '
Output: To 
 your

 not

.

,
 mine
 men and face


.

 tell
, wealthy

,
:


.:

.
,,
,

 you
:
,

,:
 stinging

.

::,
? that


.'


?

 so. it
, all



, trem
.
, to


 are
 a she
.

 he:


:

ly

:
.I


;
-
, be. I?ca he
 should I,
, to
T are, do
 my

Prompt: 'A '
Output: A 
; me,, your




,.: my
:T this
:

 with art




;And,
,,



 will

 my
,,. I!,
, yes, and and do the sire. hear
 and,
:.
.
:, let.:.;
!
, great:
,


 you are


EST
 with
 him have, and
,, portion
 mates in that a:


:

Cy



 with

Here her,

 commons, a
 to
Tell
:




I our If


--------------------------------------------------------------------------------

Training:  80%|███████████████████████████████████████████████████████████████████████████████████████████████▍                       | 4010/5000 [2:04:27<28:00,  1.70s/it, loss=6.1644, lr=1.13e-04]Step  4010/5000 | Loss: 6.7002 | LR: 1.13e-04
Training:  80%|███████████████████████████████████████████████████████████████████████████████████████████████▋                       | 4020/5000 [2:04:42<24:43,  1.51s/it, loss=6.5235, lr=1.12e-04]Step  4020/5000 | Loss: 6.6555 | LR: 1.12e-04
Training:  81%|███████████████████████████████████████████████████████████████████████████████████████████████▉                       | 4030/5000 [2:04:57<24:08,  1.49s/it, loss=6.1475, lr=1.11e-04]Step  4030/5000 | Loss: 6.6268 | LR: 1.11e-04
Training:  81%|████████████████████████████████████████████████████████████████████████████████████████████████▏                      | 4040/5000 [2:05:12<24:00,  1.50s/it, loss=7.0683, lr=1.10e-04]Step  4040/5000 | Loss: 6.6842 | LR: 1.10e-04
Training:  81%|████████████████████████████████████████████████████████████████████████████████████████████████▍                      | 4050/5000 [2:05:27<24:05,  1.52s/it, loss=6.1713, lr=1.09e-04]Step  4050/5000 | Loss: 6.9519 | LR: 1.09e-04
Training:  81%|████████████████████████████████████████████████████████████████████████████████████████████████▋                      | 4060/5000 [2:05:42<23:57,  1.53s/it, loss=6.6350, lr=1.08e-04]Step  4060/5000 | Loss: 6.7840 | LR: 1.08e-04
Training:  81%|████████████████████████████████████████████████████████████████████████████████████████████████▊                      | 4070/5000 [2:05:57<23:09,  1.49s/it, loss=6.9410, lr=1.07e-04]Step  4070/5000 | Loss: 6.8490 | LR: 1.07e-04
Training:  82%|█████████████████████████████████████████████████████████████████████████████████████████████████                      | 4080/5000 [2:06:12<22:57,  1.50s/it, loss=6.3230, lr=1.06e-04]Step  4080/5000 | Loss: 6.6987 | LR: 1.06e-04
Training:  82%|█████████████████████████████████████████████████████████████████████████████████████████████████▎                     | 4090/5000 [2:06:27<22:38,  1.49s/it, loss=6.4935, lr=1.05e-04]Step  4090/5000 | Loss: 6.6760 | LR: 1.05e-04
Training:  82%|█████████████████████████████████████████████████████████████████████████████████████████████████▌                     | 4100/5000 [2:06:42<22:20,  1.49s/it, loss=6.2184, lr=1.04e-04]Step  4100/5000 | Loss: 6.6072 | LR: 1.04e-04
Training:  82%|█████████████████████████████████████████████████████████████████████████████████████████████████▊                     | 4110/5000 [2:06:57<22:04,  1.49s/it, loss=7.4798, lr=1.03e-04]Step  4110/5000 | Loss: 6.7788 | LR: 1.03e-04
Training:  82%|██████████████████████████████████████████████████████████████████████████████████████████████████                     | 4120/5000 [2:07:12<21:56,  1.50s/it, loss=6.1281, lr=1.02e-04]Step  4120/5000 | Loss: 6.8827 | LR: 1.02e-04
Training:  83%|██████████████████████████████████████████████████████████████████████████████████████████████████▎                    | 4130/5000 [2:07:27<21:39,  1.49s/it, loss=7.0816, lr=1.01e-04]Step  4130/5000 | Loss: 6.7329 | LR: 1.01e-04
Training:  83%|██████████████████████████████████████████████████████████████████████████████████████████████████▌                    | 4140/5000 [2:07:42<21:19,  1.49s/it, loss=7.3760, lr=1.00e-04]Step  4140/5000 | Loss: 6.7657 | LR: 1.00e-04
Training:  83%|██████████████████████████████████████████████████████████████████████████████████████████████████▊                    | 4150/5000 [2:07:57<21:04,  1.49s/it, loss=6.6599, lr=9.91e-05]Step  4150/5000 | Loss: 6.7514 | LR: 9.91e-05
Training:  83%|███████████████████████████████████████████████████████████████████████████████████████████████████                    | 4160/5000 [2:08:12<21:12,  1.51s/it, loss=7.5886, lr=9.82e-05]Step  4160/5000 | Loss: 6.7128 | LR: 9.82e-05
Training:  83%|███████████████████████████████████████████████████████████████████████████████████████████████████▏                   | 4170/5000 [2:08:27<20:41,  1.50s/it, loss=6.7917, lr=9.73e-05]Step  4170/5000 | Loss: 6.9173 | LR: 9.73e-05
Training:  84%|███████████████████████████████████████████████████████████████████████████████████████████████████▍                   | 4180/5000 [2:08:42<20:21,  1.49s/it, loss=6.6722, lr=9.65e-05]Step  4180/5000 | Loss: 6.5904 | LR: 9.65e-05
Training:  84%|███████████████████████████████████████████████████████████████████████████████████████████████████▋                   | 4190/5000 [2:08:57<20:06,  1.49s/it, loss=6.6338, lr=9.56e-05]Step  4190/5000 | Loss: 6.6713 | LR: 9.56e-05
Training:  84%|███████████████████████████████████████████████████████████████████████████████████████████████████▉                   | 4200/5000 [2:09:12<19:58,  1.50s/it, loss=6.9080, lr=9.47e-05]Step  4200/5000 | Loss: 6.5917 | LR: 9.47e-05
Training:  84%|████████████████████████████████████████████████████████████████████████████████████████████████████▏                  | 4210/5000 [2:09:27<19:55,  1.51s/it, loss=6.8005, lr=9.39e-05]Step  4210/5000 | Loss: 6.8153 | LR: 9.39e-05
Training:  84%|████████████████████████████████████████████████████████████████████████████████████████████████████▍                  | 4220/5000 [2:09:42<19:24,  1.49s/it, loss=6.3318, lr=9.31e-05]Step  4220/5000 | Loss: 6.9504 | LR: 9.31e-05
Training:  85%|████████████████████████████████████████████████████████████████████████████████████████████████████▋                  | 4230/5000 [2:09:57<19:17,  1.50s/it, loss=6.2052, lr=9.22e-05]Step  4230/5000 | Loss: 6.8259 | LR: 9.22e-05
Training:  85%|████████████████████████████████████████████████████████████████████████████████████████████████████▉                  | 4240/5000 [2:10:12<19:34,  1.55s/it, loss=6.8446, lr=9.14e-05]Step  4240/5000 | Loss: 6.7901 | LR: 9.14e-05
Training:  85%|█████████████████████████████████████████████████████████████████████████████████████████████████████▏                 | 4250/5000 [2:10:28<20:14,  1.62s/it, loss=6.8050, lr=9.06e-05]Step  4250/5000 | Loss: 6.6493 | LR: 9.06e-05
Training:  85%|█████████████████████████████████████████████████████████████████████████████████████████████████████▍                 | 4260/5000 [2:10:43<19:01,  1.54s/it, loss=6.6418, lr=8.98e-05]Step  4260/5000 | Loss: 6.6854 | LR: 8.98e-05
Training:  85%|█████████████████████████████████████████████████████████████████████████████████████████████████████▋                 | 4270/5000 [2:10:59<19:12,  1.58s/it, loss=7.2587, lr=8.90e-05]Step  4270/5000 | Loss: 6.7188 | LR: 8.90e-05
Training:  86%|█████████████████████████████████████████████████████████████████████████████████████████████████████▊                 | 4280/5000 [2:11:15<18:21,  1.53s/it, loss=7.1284, lr=8.83e-05]Step  4280/5000 | Loss: 6.8772 | LR: 8.83e-05
Training:  86%|██████████████████████████████████████████████████████████████████████████████████████████████████████                 | 4290/5000 [2:11:31<18:58,  1.60s/it, loss=6.5853, lr=8.75e-05]Step  4290/5000 | Loss: 6.7813 | LR: 8.75e-05
Training:  86%|██████████████████████████████████████████████████████████████████████████████████████████████████████▎                | 4300/5000 [2:11:46<17:52,  1.53s/it, loss=6.6480, lr=8.67e-05]Step  4300/5000 | Loss: 6.7416 | LR: 8.67e-05
Training:  86%|██████████████████████████████████████████████████████████████████████████████████████████████████████▌                | 4310/5000 [2:12:02<17:50,  1.55s/it, loss=6.1378, lr=8.60e-05]Step  4310/5000 | Loss: 6.7958 | LR: 8.60e-05
Training:  86%|██████████████████████████████████████████████████████████████████████████████████████████████████████▊                | 4320/5000 [2:12:17<17:16,  1.52s/it, loss=5.9361, lr=8.53e-05]Step  4320/5000 | Loss: 6.6912 | LR: 8.53e-05
Training:  87%|███████████████████████████████████████████████████████████████████████████████████████████████████████                | 4330/5000 [2:12:32<17:01,  1.53s/it, loss=7.1034, lr=8.45e-05]Step  4330/5000 | Loss: 6.7922 | LR: 8.45e-05
Training:  87%|███████████████████████████████████████████████████████████████████████████████████████████████████████▎               | 4340/5000 [2:12:47<16:47,  1.53s/it, loss=6.7859, lr=8.38e-05]Step  4340/5000 | Loss: 6.8413 | LR: 8.38e-05
Training:  87%|███████████████████████████████████████████████████████████████████████████████████████████████████████▌               | 4350/5000 [2:13:03<16:26,  1.52s/it, loss=7.1528, lr=8.31e-05]Step  4350/5000 | Loss: 6.5798 | LR: 8.31e-05
Training:  87%|███████████████████████████████████████████████████████████████████████████████████████████████████████▊               | 4360/5000 [2:13:18<16:09,  1.52s/it, loss=6.5441, lr=8.24e-05]Step  4360/5000 | Loss: 6.6829 | LR: 8.24e-05
Training:  87%|████████████████████████████████████████████████████████████████████████████████████████████████████████               | 4370/5000 [2:13:33<15:54,  1.51s/it, loss=6.9800, lr=8.17e-05]Step  4370/5000 | Loss: 6.6433 | LR: 8.17e-05
Training:  88%|████████████████████████████████████████████████████████████████████████████████████████████████████████▏              | 4380/5000 [2:13:48<15:48,  1.53s/it, loss=6.9830, lr=8.11e-05]Step  4380/5000 | Loss: 6.9141 | LR: 8.11e-05
Training:  88%|████████████████████████████████████████████████████████████████████████████████████████████████████████▍              | 4390/5000 [2:14:03<15:30,  1.52s/it, loss=6.6066, lr=8.04e-05]Step  4390/5000 | Loss: 6.9056 | LR: 8.04e-05
Training:  88%|████████████████████████████████████████████████████████████████████████████████████████████████████████▋              | 4400/5000 [2:14:19<15:45,  1.58s/it, loss=6.2713, lr=7.97e-05]Step  4400/5000 | Loss: 6.8277 | LR: 7.97e-05
Training:  88%|████████████████████████████████████████████████████████████████████████████████████████████████████████▉              | 4410/5000 [2:14:35<15:12,  1.55s/it, loss=6.4548, lr=7.91e-05]Step  4410/5000 | Loss: 6.6899 | LR: 7.91e-05
Training:  88%|█████████████████████████████████████████████████████████████████████████████████████████████████████████▏             | 4420/5000 [2:14:50<14:28,  1.50s/it, loss=6.4807, lr=7.85e-05]Step  4420/5000 | Loss: 6.7296 | LR: 7.85e-05
Training:  89%|█████████████████████████████████████████████████████████████████████████████████████████████████████████▍             | 4430/5000 [2:15:06<15:30,  1.63s/it, loss=6.6247, lr=7.78e-05]Step  4430/5000 | Loss: 6.6376 | LR: 7.78e-05
Training:  89%|█████████████████████████████████████████████████████████████████████████████████████████████████████████▋             | 4440/5000 [2:15:22<16:10,  1.73s/it, loss=6.3271, lr=7.72e-05]Step  4440/5000 | Loss: 6.7688 | LR: 7.72e-05
Training:  89%|█████████████████████████████████████████████████████████████████████████████████████████████████████████▉             | 4450/5000 [2:15:39<14:57,  1.63s/it, loss=7.2828, lr=7.66e-05]Step  4450/5000 | Loss: 6.9017 | LR: 7.66e-05
Training:  89%|██████████████████████████████████████████████████████████████████████████████████████████████████████████▏            | 4460/5000 [2:15:55<13:58,  1.55s/it, loss=6.7083, lr=7.60e-05]Step  4460/5000 | Loss: 6.7432 | LR: 7.60e-05
Training:  89%|██████████████████████████████████████████████████████████████████████████████████████████████████████████▍            | 4470/5000 [2:16:11<13:55,  1.58s/it, loss=6.2083, lr=7.54e-05]Step  4470/5000 | Loss: 6.8086 | LR: 7.54e-05
Training:  90%|██████████████████████████████████████████████████████████████████████████████████████████████████████████▌            | 4480/5000 [2:16:27<13:26,  1.55s/it, loss=6.5199, lr=7.49e-05]Step  4480/5000 | Loss: 6.7273 | LR: 7.49e-05
Training:  90%|██████████████████████████████████████████████████████████████████████████████████████████████████████████▊            | 4490/5000 [2:16:44<14:10,  1.67s/it, loss=7.0977, lr=7.43e-05]Step  4490/5000 | Loss: 6.6676 | LR: 7.43e-05
Training:  90%|███████████████████████████████████████████████████████████████████████████████████████████████████████████            | 4500/5000 [2:16:59<13:02,  1.57s/it, loss=6.4721, lr=7.38e-05]Step  4500/5000 | Loss: 6.9545 | LR: 7.38e-05

✓ Checkpoint saved: checkpoints/checkpoint_step_4500.pt

--------------------------------------------------------------------------------
Sample Generation at Step 4500:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The ::On

, you

 silence,
 for,
 complain with



,




.



 not spleen you,
, or
 her
 this beside your,
:?.

 I, we:, me,,
 you good,.

:
,

,

:

: have a



 master:,,

, he


,::

 an is not




 down,.:



T



 as

,To in
,;:,

,
:

 not
 my,
,

 to I

Prompt: 'In '
Output: In 

And



,, her
 is be me with,


 that
 ID

:
 her

: must



 your
 the

:
 a,
 youly.

sw is be.A done
,:
And?; with


 from
 more
:And willasc several for.,
,:;
 made for;
 me

 to

'sAnd not
,
LO,
 ofTo,,
,
 the I,

,

 thee


 yet
 he,; let
 my

,



,:

, as


,:


Prompt: 'To '
Output: To 

 shall
::!. with
,:
,,



.
 your
,

 my;
 it
:. I:,

But

 Even: you
,
 father
 what
:, his honour
:,
 that in
 Bapt,
:,, of brothers, is be






iously
!
,

 patient

; I
 his
,,
With


ailing haveAnd,: of hate
 is
I

.


 v my not
 the
.

:
 and, he as
.

.,
.,
 the:

:


Prompt: 'A '
Output: A .

 be.
 so
,, was shall did

 which


,
 I you the




 were'
,
 in, you:
., and,


 should
:
 have:


And
.

,
 you
.


 not
ful


 hail

 have:? of


,


, can revenge
,
 I me
 have



,:
And,, yet,



.:
 thisAnd
: in, so

 will

:::
 reverenceiled or well

:.

Now,

 you
 that

--------------------------------------------------------------------------------

Training:  90%|███████████████████████████████████████████████████████████████████████████████████████████████████████████▎           | 4510/5000 [2:17:31<14:09,  1.73s/it, loss=6.6858, lr=7.32e-05]Step  4510/5000 | Loss: 6.7084 | LR: 7.32e-05
Training:  90%|███████████████████████████████████████████████████████████████████████████████████████████████████████████▌           | 4520/5000 [2:17:46<12:09,  1.52s/it, loss=7.3369, lr=7.27e-05]Step  4520/5000 | Loss: 6.6948 | LR: 7.27e-05
Training:  91%|███████████████████████████████████████████████████████████████████████████████████████████████████████████▊           | 4530/5000 [2:18:02<11:49,  1.51s/it, loss=6.5929, lr=7.22e-05]Step  4530/5000 | Loss: 6.5908 | LR: 7.22e-05
Training:  91%|████████████████████████████████████████████████████████████████████████████████████████████████████████████           | 4540/5000 [2:18:17<11:34,  1.51s/it, loss=7.0721, lr=7.17e-05]Step  4540/5000 | Loss: 6.7188 | LR: 7.17e-05
Training:  91%|████████████████████████████████████████████████████████████████████████████████████████████████████████████▎          | 4550/5000 [2:18:32<11:24,  1.52s/it, loss=6.7634, lr=7.12e-05]Step  4550/5000 | Loss: 6.9866 | LR: 7.12e-05
Training:  91%|████████████████████████████████████████████████████████████████████████████████████████████████████████████▌          | 4560/5000 [2:18:47<11:04,  1.51s/it, loss=7.0600, lr=7.07e-05]Step  4560/5000 | Loss: 6.8152 | LR: 7.07e-05
Training:  91%|████████████████████████████████████████████████████████████████████████████████████████████████████████████▊          | 4570/5000 [2:19:02<11:06,  1.55s/it, loss=6.4501, lr=7.02e-05]Step  4570/5000 | Loss: 6.8503 | LR: 7.02e-05
Training:  92%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████          | 4580/5000 [2:19:18<10:51,  1.55s/it, loss=6.4407, lr=6.97e-05]Step  4580/5000 | Loss: 6.7397 | LR: 6.97e-05
Training:  92%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████▏         | 4590/5000 [2:19:33<10:18,  1.51s/it, loss=6.3764, lr=6.93e-05]Step  4590/5000 | Loss: 6.6861 | LR: 6.93e-05
Training:  92%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████▍         | 4600/5000 [2:19:48<10:02,  1.51s/it, loss=6.4261, lr=6.88e-05]Step  4600/5000 | Loss: 6.6258 | LR: 6.88e-05
Training:  92%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████▋         | 4610/5000 [2:20:03<09:48,  1.51s/it, loss=7.0203, lr=6.84e-05]Step  4610/5000 | Loss: 6.8189 | LR: 6.84e-05
Training:  92%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████▉         | 4620/5000 [2:20:19<09:40,  1.53s/it, loss=6.6861, lr=6.80e-05]Step  4620/5000 | Loss: 6.8936 | LR: 6.80e-05
Training:  93%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████▏        | 4630/5000 [2:20:34<09:34,  1.55s/it, loss=7.0682, lr=6.76e-05]Step  4630/5000 | Loss: 6.7851 | LR: 6.76e-05
Training:  93%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████▍        | 4640/5000 [2:20:49<09:04,  1.51s/it, loss=7.5079, lr=6.72e-05]Step  4640/5000 | Loss: 6.8144 | LR: 6.72e-05
Training:  93%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████▋        | 4650/5000 [2:21:04<08:49,  1.51s/it, loss=7.3689, lr=6.68e-05]Step  4650/5000 | Loss: 6.7521 | LR: 6.68e-05
Training:  93%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████▉        | 4660/5000 [2:21:20<08:34,  1.51s/it, loss=6.9967, lr=6.64e-05]Step  4660/5000 | Loss: 6.7419 | LR: 6.64e-05
Training:  93%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████▏       | 4670/5000 [2:21:35<08:19,  1.51s/it, loss=6.0243, lr=6.60e-05]Step  4670/5000 | Loss: 6.9385 | LR: 6.60e-05
Training:  94%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████▍       | 4680/5000 [2:21:51<09:28,  1.78s/it, loss=6.4894, lr=6.57e-05]Step  4680/5000 | Loss: 6.5823 | LR: 6.57e-05
Training:  94%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████▌       | 4690/5000 [2:22:15<11:50,  2.29s/it, loss=6.3674, lr=6.53e-05]Step  4690/5000 | Loss: 6.7086 | LR: 6.53e-05
Training:  94%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████▊       | 4700/5000 [2:22:36<11:04,  2.22s/it, loss=7.1700, lr=6.50e-05]Step  4700/5000 | Loss: 6.5904 | LR: 6.50e-05
Training:  94%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████       | 4710/5000 [2:22:55<09:11,  1.90s/it, loss=6.5135, lr=6.47e-05]Step  4710/5000 | Loss: 6.8396 | LR: 6.47e-05
Training:  94%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████▎      | 4720/5000 [2:23:14<08:44,  1.87s/it, loss=7.2581, lr=6.43e-05]Step  4720/5000 | Loss: 6.9888 | LR: 6.43e-05
Training:  95%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████▌      | 4730/5000 [2:23:35<09:49,  2.18s/it, loss=6.7390, lr=6.40e-05]Step  4730/5000 | Loss: 6.8461 | LR: 6.40e-05
Training:  95%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████▊      | 4740/5000 [2:23:53<07:34,  1.75s/it, loss=7.5272, lr=6.37e-05]Step  4740/5000 | Loss: 6.7912 | LR: 6.37e-05
Training:  95%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████      | 4750/5000 [2:24:10<07:16,  1.74s/it, loss=6.4424, lr=6.35e-05]Step  4750/5000 | Loss: 6.6506 | LR: 6.35e-05
Training:  95%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████▎     | 4760/5000 [2:24:31<07:53,  1.97s/it, loss=6.5286, lr=6.32e-05]Step  4760/5000 | Loss: 6.7195 | LR: 6.32e-05
Training:  95%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████▌     | 4770/5000 [2:24:50<06:54,  1.80s/it, loss=6.4037, lr=6.29e-05]Step  4770/5000 | Loss: 6.7477 | LR: 6.29e-05
Training:  96%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████▊     | 4780/5000 [2:25:09<07:10,  1.96s/it, loss=7.0717, lr=6.27e-05]Step  4780/5000 | Loss: 6.9021 | LR: 6.27e-05
Training:  96%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████     | 4790/5000 [2:25:31<07:06,  2.03s/it, loss=6.3244, lr=6.24e-05]Step  4790/5000 | Loss: 6.7929 | LR: 6.24e-05
Training:  96%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████▏    | 4800/5000 [2:25:52<07:16,  2.18s/it, loss=7.6760, lr=6.22e-05]Step  4800/5000 | Loss: 6.7757 | LR: 6.22e-05
Training:  96%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████▍    | 4810/5000 [2:26:10<05:50,  1.84s/it, loss=6.4454, lr=6.20e-05]Step  4810/5000 | Loss: 6.8068 | LR: 6.20e-05
Training:  96%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████▋    | 4820/5000 [2:26:28<05:32,  1.85s/it, loss=6.1325, lr=6.18e-05]Step  4820/5000 | Loss: 6.6992 | LR: 6.18e-05
Training:  97%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████▉    | 4830/5000 [2:26:45<04:43,  1.67s/it, loss=6.2383, lr=6.16e-05]Step  4830/5000 | Loss: 6.8610 | LR: 6.16e-05
Training:  97%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████▏   | 4840/5000 [2:27:01<04:17,  1.61s/it, loss=6.5684, lr=6.14e-05]Step  4840/5000 | Loss: 6.8348 | LR: 6.14e-05
Training:  97%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████▍   | 4850/5000 [2:27:18<04:01,  1.61s/it, loss=6.3256, lr=6.12e-05]Step  4850/5000 | Loss: 6.6030 | LR: 6.12e-05
Training:  97%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████▋   | 4860/5000 [2:27:36<04:26,  1.90s/it, loss=6.5494, lr=6.11e-05]Step  4860/5000 | Loss: 6.6761 | LR: 6.11e-05
Training:  97%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████▉   | 4870/5000 [2:27:56<03:49,  1.76s/it, loss=6.6161, lr=6.09e-05]Step  4870/5000 | Loss: 6.6673 | LR: 6.09e-05
Training:  98%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▏  | 4880/5000 [2:28:13<03:15,  1.63s/it, loss=7.1155, lr=6.08e-05]Step  4880/5000 | Loss: 6.9300 | LR: 6.08e-05
Training:  98%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▍  | 4890/5000 [2:28:29<02:57,  1.61s/it, loss=6.4418, lr=6.07e-05]Step  4890/5000 | Loss: 6.9119 | LR: 6.07e-05
Training:  98%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▌  | 4900/5000 [2:28:46<02:53,  1.74s/it, loss=6.2016, lr=6.06e-05]Step  4900/5000 | Loss: 6.8483 | LR: 6.06e-05
Training:  98%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▊  | 4910/5000 [2:29:02<02:26,  1.63s/it, loss=6.4648, lr=6.04e-05]Step  4910/5000 | Loss: 6.7083 | LR: 6.04e-05
Training:  98%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████  | 4920/5000 [2:29:19<02:10,  1.63s/it, loss=6.3446, lr=6.04e-05]Step  4920/5000 | Loss: 6.7589 | LR: 6.04e-05
Training:  99%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▎ | 4930/5000 [2:29:39<03:05,  2.66s/it, loss=6.5253, lr=6.03e-05]Step  4930/5000 | Loss: 6.6484 | LR: 6.03e-05
Training:  99%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▌ | 4940/5000 [2:29:59<01:52,  1.88s/it, loss=7.0117, lr=6.02e-05]Step  4940/5000 | Loss: 6.7723 | LR: 6.02e-05
Training:  99%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▊ | 4950/5000 [2:30:18<01:31,  1.82s/it, loss=6.6284, lr=6.01e-05]Step  4950/5000 | Loss: 6.9294 | LR: 6.01e-05
Training:  99%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████ | 4960/5000 [2:30:37<01:12,  1.81s/it, loss=6.5848, lr=6.01e-05]Step  4960/5000 | Loss: 6.7704 | LR: 6.01e-05
Training:  99%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▎| 4970/5000 [2:30:57<01:05,  2.17s/it, loss=6.9724, lr=6.00e-05]Step  4970/5000 | Loss: 6.8362 | LR: 6.00e-05
Training: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▌| 4980/5000 [2:31:18<00:43,  2.17s/it, loss=5.9169, lr=6.00e-05]Step  4980/5000 | Loss: 6.7635 | LR: 6.00e-05
Training: 100%|██████████████████████████████████████████████████████████████████████████████████████████████████████████████████████▊| 4990/5000 [2:31:39<00:22,  2.27s/it, loss=7.3942, lr=6.00e-05]Step  4990/5000 | Loss: 6.6792 | LR: 6.00e-05
Training: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 5000/5000 [2:32:02<00:00,  2.16s/it, loss=6.0993, lr=6.00e-05]Step  5000/5000 | Loss: 6.9762 | LR: 6.00e-05

✓ Checkpoint saved: checkpoints/checkpoint_step_5000.pt

--------------------------------------------------------------------------------
Sample Generation at Step 5000:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The ::


alls would
:

 drunken,
.,


 keep be uponOf? I's
 so when toupt

., wa
 us
 and,, not

 you

 in
 instance;


 this such,: in


.




 for,
 the have helping

 so
:

,.,::
. I
'd
O you if


,

, will
 I
, by
 this
 you slaves thy
 he
,
;


 the
,


,

; gentlemanial
:
.

, what you,:
?


Prompt: 'In '
Output: In 

: god,,

 not

 him

:: the of
:

;
.
 you
, of
 it to it:



:
 diss his

.
,,
A

 would me; in aIO
 it


. makebest
:

: him one
 king gross itI
,
,

 and


 her,
 I what

To
,




:,

 the.
 my come



,:Stand

:
arn., shall

,
,
.?

 them is
:.' not
,io-


Prompt: 'To '
Output: To ,
,., cop,
.,
,

 the:

est
.I?And and
 better


.


 usWe,



:, not? not.,
 so





, Lewis way
, me,;,

::,

 him latest, he
 the:
,'

?,

 you
 so
 you

 have
,:,:

 you,, that
,



 his
,,
,;
 aBut

 a

!:.



And?.
,
 him his as
 say at;
 I

Prompt: 'A '
Output: A ,

:
 have
; the
 fromThust
 and

,.
 thou:,
ToSe
?.,!
 more
., they
,,.,
 him I
 your the


,:As will
 you,:, not
,,:ET

:::
?
 the
.

 you

 in:: have


anted,
.,Th that,
.?:


.




:

 to
 me,:
 I,

 was
 public

 orL, you

,
,

, I
,: is of,

 you

--------------------------------------------------------------------------------


✓ Final model saved: checkpoints/final_model.pt

================================================================================
Training Complete!
================================================================================
Training: 100%|███████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 5000/5000 [2:32:26<00:00,  1.83s/it, loss=6.0993, lr=6.00e-05]

================================================================================

Loading checkpoint from: checkpoints/checkpoint_step_5000.pt
Checkpoint loaded successfully!
  Starting step: 5000
  Last loss: 6.0993

Device Configuration:
  Device: Apple Silicon (MPS)
  Mixed Precision: True
  Precision Type: torch.float16

Loading SmolLM2 tokenizer...
Tokenizer loaded: GPT2TokenizerFast
Vocabulary size: 49152

Loading dataset...
Tokenizing text from input.txt...
Dataset loaded from input.txt
Total characters: 1,115,394
Vocabulary size: 49152
Total tokens: 340,992
Compression ratio: 3.27 chars/token
Tokens per batch: 128 (4 sequences × 32 tokens)
Number of batches: 2,664

Initializing model...
Model parameters: 134,515,008
Device: mps
Using fused AdamW optimizer
Optimizer state loaded successfully!

================================================================================
Starting Training
================================================================================
Max steps: 5050
Batch size: 4
Batches per epoch: 2,664
Gradient accumulation: 16
Effective batch size: 64
Warmup steps: 100
Checkpoint every: 500 steps
================================================================================


Training:   0%|                                                                                                                                                                | 0/50 [00:00<?, ?it/s]huggingface/
Training:  20%|█████████████████████████                                                                                                    | 10/50 [00:15<00:59,  1.49s/it, loss=6.0844, lr=6.01e-05]Step  5010/5050 | Loss: 6.7226 | LR: 6.01e-05
Training:  40%|██████████████████████████████████████████████████                                                                           | 20/50 [00:30<00:45,  1.50s/it, loss=6.5574, lr=6.00e-05]Step  5020/5050 | Loss: 6.7215 | LR: 6.00e-05
Training:  60%|███████████████████████████████████████████████████████████████████████████                                                  | 30/50 [00:45<00:30,  1.50s/it, loss=6.4610, lr=6.00e-05]Step  5030/5050 | Loss: 6.5833 | LR: 6.00e-05
Training:  80%|████████████████████████████████████████████████████████████████████████████████████████████████████                         | 40/50 [01:00<00:14,  1.50s/it, loss=6.4332, lr=6.00e-05]Step  5040/5050 | Loss: 6.7591 | LR: 6.00e-05
Training: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 50/50 [01:15<00:00,  1.51s/it, loss=6.4866, lr=6.00e-05]Step  5050/5050 | Loss: 6.9841 | LR: 6.00e-05
Training: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 50/50 [01:15<00:00,  1.50s/it, loss=6.4866, lr=6.00e-05]

✓ Final checkpoint saved: checkpoints/checkpoint_step_5050.pt

--------------------------------------------------------------------------------
Sample Generation at Step 5050:
--------------------------------------------------------------------------------
Prompt: 'The '
Output: The ,My. now
ToB
,
 blow

 have
. and and
are

, of,
 fo be
,First:!



 of

 thee the
great

!,,
 and

 my,,,.
 dieio to who
:,,iningTo-
 to
 l tou
 this
 I I'd
;,

 hunger
,!: me: his I
,
 do noble to


 mad:
,
's

:est






 in imagined of, here
 thy

's

--

, say he crush onWe. he of in
 andStill is

Prompt: 'In '
Output: In  my,,.
.

,

 se
AR, the

 house,:
 in


 but here.makers.
I
Then,
's



:.I:,,,
 have therefore
. un:
And all the on,,
,

OL? saying created made
 no your
 time the him, to!
 of driftThe toB
 superflu'dAy the


 your me ourThe, hither of the:.. his;LO

,
, I,
 the my
 OThe, my the
,


 odds, hath

 will to,
,' be
,!
 face'd,

Prompt: 'To '
Output: To  of

 baby and, of

 make a

eness

., but,
:,
orthy


 find, '

m in
;,


I:
 our


,:
:,As

;
 wordamb
 fortune territories renowned:
.ing
back notIO I


,,
,


 my


 not you come


;You innoc


,

 by
:

an
 honour

 and

 of
'd

,

,


 you or him my and
,!
,
: who my
,,

:: the,

Prompt: 'A '
Output: A ,, d the.
, my

:
 meU
 were the
,
f


 so not inAnd
,




,,US be

. her the
itor.
Cannot
,,
 to hold

, the
Y:

 of
 I,:
EN on

 biting, to
 to all help,
 the.
, be sunLook

 thee:. to
I willITo, dry

 of in
,
 you

., I a:;:.
:ER
,
By,
;:


 does,
 swept so to
.; I with
 with that:

--------------------------------------------------------------------------------


================================================================================
Training Complete!
================================================================================
narasimhateja@adas-MacBook-Pro smollm2 % 
```