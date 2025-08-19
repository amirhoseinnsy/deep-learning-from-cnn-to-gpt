# Language Modeling with Transformers

This repository contains an assignment focused on understanding and implementing Transformer-based language models. It covers the fundamental architecture of the Transformer, the training methodologies of modern Large Language Models (LLMs), and culminates in a practical implementation of a GPT-like model for text generation.

## Table of Contents
- [Part 1: The Transformer Architecture](#-part-1--the-transformer-architecture)
- [Part 2: Large Language Model (LLM) Training Phases](#-part-2--large-language-model-llm-training-phases)
- [Part 3: Dataset](#-part-3--dataset)
- [Project Goals](#-project-goals)
- [Installation](#installation)
- [Usage](#usage)

---

## 📌 Part 1 – The Transformer Architecture

This section provides a review of the original encoder-decoder structure as introduced by Vaswani et al. in the paper "Attention Is All You Need" (2017).

### Key Components

-   **Encoder**: Processes the input text sequence and generates rich, contextual representations for each token.
-   **Decoder**: Generates the output sequence token by token, attending to both the encoder's output and the tokens it has previously generated.
-   **Core Mechanisms**:
    -   **Multi-Head Self-Attention**: Allows the model to weigh the importance of different words in the input and output sequences.
    -   **Position-wise Feed-Forward Networks**: Applied independently to each position.
    -   **Residual Connections & Layer Normalization**: Help stabilize training for deep networks.

### Analyzed Parameters
The architecture for this assignment was configured with the following parameters:
-   **Vocabulary Size**: 1000
-   **Embedding Dimension**: 1024
-   **Hidden Size**: 768
-   **Encoder Blocks**: 6
-   **Decoder Blocks**: 8
-   **Attention Heads**: 6

---

## 📌 Part 2 – Large Language Model (LLM) Training Phases

Modern LLMs like GPT and LLaMA are not trained in a single step. Their development involves a sophisticated, multi-phase process to achieve high performance and alignment with human intent.

### 1. Pretraining

-   **Objective**: To learn general-purpose knowledge, grammar, reasoning abilities, and language patterns.
-   **Data**: Trained on massive, unlabeled text corpora from the internet, books, and other sources.
-   **Outcome**: The resulting base model understands language but is not yet specialized for specific tasks or instructions.

### 2. Supervised Fine-Tuning (SFT)

-   **Objective**: To align the model's outputs with human expectations and teach it to follow instructions.
-   **Data**: Trained on a smaller, high-quality dataset of human-labeled examples, such as question-answer pairs, summaries, and dialogues.
-   **Outcome**: The model learns to be more helpful and respond in a structured, conversational manner.

### 3. Reinforcement Learning with Human Feedback (RLHF)

-   **Objective**: To further refine the model's behavior, maximizing helpfulness, honesty, and safety while minimizing harmful outputs.
-   **Process**:
    1.  A "reward model" is trained to predict which of two model responses a human would prefer.
    2.  The LLM's policy is then optimized using this reward model, effectively learning to generate responses that score highly according to human preferences.

---

## 📌 Part 3 – Dataset

### Friends TV Show Scripts

To make the text generation task more focused and entertaining, this project uses a dataset consisting of scripts from the popular TV show *Friends*. This provides a consistent domain of conversational dialogue, character personas, and humor for the model to learn from.

---

## 🎯 Project Goals

-   Understand the mechanics of the Transformer architecture, especially the self-attention mechanism.
-   Learn the standard training pipeline for modern LLMs.
-   Implement a decoder-only, GPT-like model for a text generation task.
-   Train the model on a specific domain (Friends TV show scripts) to generate contextually relevant text.

---

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/your-repository-name.git
    cd your-repository-name
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: `venv\Scripts\activate`
    ```

3.  **Install the required dependencies:**

## Usage

run main.py
