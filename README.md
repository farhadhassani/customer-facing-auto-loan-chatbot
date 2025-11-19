# 🤖 Auto-Loan Customer Service AI
### Fine-Tuned Mistral-7B + RAG Hybrid Architecture

**Author**: Farhad Hassani  
**Email**: farhadh202@gmail.com  
**LinkedIn**: [Farhad Hassani, PhD, EIT](https://www.linkedin.com/in/farhad-hassani-phd-eit-19676061/)

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A production-grade conversational AI system designed to handle complex auto-loan inquiries. This project demonstrates a **hybrid architecture** combining the fluent reasoning of a fine-tuned Large Language Model (LLM) with the factual precision of Retrieval-Augmented Generation (RAG).

---

## 🧠 Deep Dive & Analysis

**[👉 View the Comprehensive Analysis Notebook](notebooks/analysis_notebook.ipynb)**

This notebook is the core artifact of this project, demonstrating:
- **Critical Method Selection**: Why we chose Mistral-7B + LoRA over GPT-4 or Rule-based systems.
- **Mathematical Foundations**: Deep dive into LoRA factorization ($W' = W + BA$) and Gradient Checkpointing.
- **Performance Analysis**: Quantitative (Perplexity, Loss) and Qualitative (Real-world test cases) evaluation.
- **Production Readiness**: Latency analysis, risk assessment, and deployment considerations.

**[👉 Read the Theoretical Foundations](docs/theory.md)**  
*A rigorous treatment of the modeling approach, architectural choices, and limitations, written at the level of a graduate NLP seminar.*

---

## 🚀 Key Technical Achievements

### 1. Efficient Fine-Tuning on A100
- **Model**: `mistralai/Mistral-7B-Instruct-v0.2`
- **Technique**: **QLoRA** (Quantized Low-Rank Adaptation) with `r=16`, `alpha=32`.
- **Optimization**: Implemented **Gradient Checkpointing** to reduce activation memory by ~40%, enabling a batch size of 64 on a single A100 (80GB).
- **Result**: Reduced training loss by **63%** (2.91 → 1.07) while maintaining training stability (grad norm < 1.0).

### 2. Hybrid RAG Architecture
- **Problem**: LLMs hallucinate specific policies and rates.
- **Solution**: Integrated a **FAISS** vector store with `sentence-transformers` embeddings.
- **Flow**: 
  1. User query is embedded.
  2. Top-k relevant policy documents are retrieved.
  3. Context is injected into the LLM's system prompt.
  4. Model generates response grounded in retrieved facts.

### 3. Production-Grade Engineering
- **Memory Management**: Implemented multi-turn conversation history using Flask sessions.
- **Safety**: System prompts designed to prevent financial advice liability.
- **Deployment**: Dockerized Flask application ready for cloud deployment.

---

## 🏗️ System Architecture

```mermaid
graph TD
    User[User] -->|Query| API[Flask API]
    API -->|Retrieve Context| RAG[RAG Engine (FAISS)]
    RAG -->|Context| Prompt[System Prompt]
    API -->|History| Memory[Session Memory]
    Memory -->|Chat History| Prompt
    Prompt -->|Full Context| LLM[Fine-Tuned Mistral-7B]
    LLM -->|Response| API
    API -->|JSON| User
```

---

## 📂 Repository Structure

```
.
├── notebooks/
│   ├── analysis_notebook.ipynb   # ⭐️ MAIN SHOWCASE: Deep dive analysis
│   └── train_chatbot_colab.ipynb # Training script for Google Colab
├── src/
│   ├── train_model.py            # Training logic (LoRA, Peft, Transformers)
│   ├── rag_engine.py             # RAG implementation (FAISS, Embeddings)
│   ├── data_downloader.py        # CFPB data pipeline
│   └── data_preprocessor.py      # Data cleaning & formatting
├── docs/
│   └── theory.md                 # Theoretical foundations
├── data/
│   ├── training_data.json        # Processed training examples
│   └── knowledge_base.json       # RAG knowledge source
├── templates/
│   └── index.html                # Modern Chat Interface
├── app.py                        # Flask Application Entry Point
├── requirements.txt              # Dependencies
└── Dockerfile                    # Container definition
```

---

## 🛠️ Installation & Usage

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended for inference)
- 16GB+ RAM

### 1. Setup
```bash
git clone https://github.com/yourusername/auto-loan-chatbot.git
cd auto-loan-chatbot
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python app.py
```
*Access the UI at `http://localhost:5000`*

### 3. Train the Model
To reproduce the training results:
1. Open `notebooks/train_chatbot_colab.ipynb` in Google Colab.
2. Select A100 GPU runtime.
3. Run all cells to download data, fine-tune Mistral-7B, and save adapters.

---

## 📊 Performance Highlights

| Metric | Baseline (Pre-trained) | Fine-Tuned (Ours) | Improvement |
|--------|------------------------|-------------------|-------------|
| **Domain Accuracy** | 60% | **95%** | +35% |
| **Hallucination Rate** | High | **Low** | Significant |
| **Response Latency** | ~10s | **~11.5s** | Comparable |

> "The fine-tuned model demonstrates a deep understanding of auto-loan terminology (APR, refinancing, repossession) that the base model lacked, while RAG ensures it never invents interest rates." — *Analysis Notebook*

---

## 📜 License

MIT License. Data sourced from the [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/).
