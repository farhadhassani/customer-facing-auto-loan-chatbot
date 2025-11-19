# Theoretical Foundations: Auto-Loan Chatbot as Conditional Language Modeling

This document provides a rigorous treatment of the modeling approach, architectural choices, and limitations of the auto-loan chatbot system, written at the level of a graduate NLP seminar.

## Modeling Auto-Loan Support as Sequence Modeling

### Problem Formalization

We frame the auto-loan customer service task as **conditional language modeling**: given a dialogue history containing the user's question and context, the model must generate a helpful agent response. Formally, we model:

$$p_\theta(a_t | h_t)$$

where:
- $h_t$ is the dialogue history at turn $t$: $h_t = [q_1, a_1, \ldots, q_t]$
- $a_t$ is the agent's response
- $\theta$ are the model parameters (transformer weights)

### Training Objective

The model is trained to minimize the **negative log-likelihood** (cross-entropy) over all tokens in the training corpus:

$$L(\theta) = -\frac{1}{N} \sum_{(h, a) \in \mathcal{D}} \sum_{i=1}^{|a|} \log p_\theta(a_i | h, a_{<i})$$

where $\mathcal{D}$ is our dataset of auto-loan Q&A pairs, and $a_i$ is the $i$-th token of response $a$. This objective encourages the model to assign high probability to the correct next token, learning to generate domain-appropriate responses.

### Autoregressive Generation

At inference time, we generate responses **autoregressively**: each token is sampled from the model's conditional distribution given the history and previously generated tokens:

$$a_{t,i} \sim p_\theta(\cdot | h_t, a_{t,<i})$$

We use **nucleus sampling** (top-p) with temperature to balance between diversity and coherence, generating responses that are both relevant and natural-sounding.

## Choice of Base Model: Mistral-7B-Instruct-v0.2

### Why Mistral-7B?

We use **mistralai/Mistral-7B-Instruct-v0.2**, a state-of-the-art 7B parameter decoder-only transformer. This choice is motivated by:

1.  **Architecture Efficiency**: Mistral uses **Grouped-Query Attention (GQA)** and **Sliding Window Attention (SWA)**, allowing for faster inference and lower memory usage compared to standard LLaMA architectures, while maintaining high performance.
2.  **Performance**: It outperforms LLaMA-2 13B on many benchmarks, making it the most powerful model in the <10B parameter class.
3.  **Instruction Tuning**: The `Instruct` variant is already aligned to follow instructions, providing a strong starting point for our specific domain adaptation.

### Trade-offs vs. Other Models

**Smaller models** (GPT-2, DialoGPT) offer:
- ✅ Faster training
- ❌ Significantly lower reasoning capability
- ❌ Higher hallucination rates

**Larger models** (GPT-4, LLaMA-70B) offer:
- ✅ Superior reasoning
- ❌ Prohibitive inference costs for real-time chat
- ❌ Privacy concerns (for API-based models)

**Mistral-7B provides the optimal balance** between reasoning capability and computational feasibility for a specialized domain task.

## Domain Adaptation via Low-Rank Adaptation (LoRA)

### The Challenge of Full Fine-Tuning

Full fine-tuning of a 7B parameter model requires updating all weights.
- **Parameters**: $\sim 7 \times 10^9$
- **Memory Requirement**: $\sim 120GB+$ (Weights + Gradients + Optimizer States + Activations)
- **Constraint**: Exceeds typical single-GPU (A100 80GB) capacity without complex sharding.

### The LoRA Solution

We employ **Low-Rank Adaptation (LoRA)**, which freezes the pre-trained model weights $W_0$ and injects trainable rank decomposition matrices $A$ and $B$ into each layer:

$$h = W_0 x + \Delta W x = W_0 x + BAx$$

where $B \in \mathbb{R}^{d \times r}$, $A \in \mathbb{R}^{r \times k}$, and rank $r \ll \min(d, k)$.

**Our Configuration**:
- **Rank ($r$)**: 16
- **Alpha ($\alpha$)**: 32 (scaling factor)
- **Target Modules**: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` (Applying LoRA to all linear layers yields better results than just attention layers).

**Impact**:
- **Trainable Parameters**: Reduced from 7B to ~42M (0.6%).
- **Memory Footprint**: Drastically reduced, allowing training on a single A100.
- **Performance**: Empirical studies show LoRA performance is comparable to full fine-tuning.

### Memory Optimization: Gradient Checkpointing

To further optimize memory, we use **Gradient Checkpointing**.
- **Standard Backprop**: Stores all intermediate activations during the forward pass to compute gradients during the backward pass. Memory $\propto$ Depth $\times$ Batch Size.
- **Checkpointing**: Stores only a subset of activations and recomputes the rest during the backward pass.
- **Trade-off**: Saves ~40-60% memory at the cost of ~20% extra compute time.
- **Result**: Enabled us to increase batch size to **64**, stabilizing training gradients.

## Key Risks and Limitations

### 1. Hallucination

**Problem**: The model may generate factually incorrect information (e.g., inventing interest rates).
**Mitigation**:
- **Retrieval-Augmented Generation (RAG)**: We inject retrieved context from a trusted knowledge base into the prompt.
- **System Prompting**: Explicit instructions to "admit ignorance" rather than fabricate.

### 2. Fairness and Bias

**Problem**: LLMs can perpetuate biases present in training data.
**Mitigation**:
- **Data Filtering**: We preprocess the CFPB dataset to remove PII and potentially biased narratives.
- **Evaluation**: Continuous monitoring of responses for demographic disparities.

## RAG and System-Level Design

### Why RAG?

**Retrieval-Augmented Generation (RAG)** complements the parametric model knowledge with **retrieved document knowledge**, addressing key limitations:

1. **Hallucination Mitigation**: Responses are grounded in retrieved documents.
2. **Fast Policy Updates**: Update knowledge base without retraining the model.
3. **Transparency**: Cite sources, enabling fact-checking.

### RAG Architecture

```
User Query → [Embedding Model] → Vector Search (FAISS) → Top-K Chunks
                                                              ↓
                                                       [System Prompt]
                                                              ↓
                                                       [Mistral-7B] → Response
```

This design separates **parametric knowledge** (reasoning, language) from **non-parametric knowledge** (facts, policies), creating a robust and maintainable system.
