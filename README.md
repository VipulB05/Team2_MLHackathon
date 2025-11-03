# Hangman AI: HMM + Deep Q-Network Solution

## Team 2 - ML Hackathon Submission

**Team Members:**
- Vipul B : PES1UG23AM351
- Sruthi M : PES1UG23AM318
- Smrithi S : PES1UG23AM307
- Yashas J : PES1UG23AM357

**Course:** UE23CS352A Machine Learning Hackathon  
**Department:** AIML

---

A hybrid intelligent Hangman assistant combining **Hidden Markov Models (HMM)** with **Deep Q-Network (DQN) Reinforcement Learning** to solve Hangman puzzles with maximum efficiency.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Evaluation & Scoring](#evaluation--scoring)
- [Results](#results)
- [Troubleshooting](#troubleshooting)

---

## Overview

This project implements a sophisticated Hangman-solving agent that:
- **Learns English letter patterns** using Hidden Markov Models with positional awareness
- **Adapts strategy** using Deep Q-Network reinforcement learning
- **Combines both approaches** (99% HMM + 1% DQN) for optimal performance
- **Achieves 30%+ win rate** on 2000-game evaluation sets

### Key Features
- Positional HMM with hierarchical backoff (trigram, bigram, unigram)
- DQN with experience replay and target networks
- 53-feature state representation (guessed letters + lives + HMM probabilities)
- Custom reward function aligned with competition scoring
- Interactive demo mode for testing

---

## System Architecture

### Part 1: Hidden Markov Model (Statistical Foundation)
```
Corpus (50K words) → HMM Training → Letter Probabilities
                         ↓
       Hierarchical Backoff Strategy
```

**Features:**
- Separate HMM models for each word length (1-30 characters)
- Position-aware probability distributions
- Laplace smoothing for unseen patterns
- Bidirectional context analysis (left + right neighbors)

### Part 2: Deep Q-Network (Adaptive Learning)
```
State (53 features) → DQN Neural Network → Q-values (26 actions)
                           ↓
         Experience Replay + Target Network
```

**Features:**
- 3-layer MLP: 53 → 128 → 128 → 26
- Off-policy learning with replay buffer (10K capacity)
- Target network for stability (updated every 10 episodes)
- Epsilon-greedy exploration (0.3 → 0.01 decay)

### Hybrid Decision Making
```python
Combined = 0.99 × HMM_probabilities + 0.01 × DQN_Q_values
Action = argmax(Combined)
```

---

## Requirements

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: Minimum 4GB (8GB recommended for training)
- **GPU**: Optional (CUDA-compatible for faster training)
- **Storage**: ~500MB for models and data

### Python Dependencies

```txt
numpy>=1.21.0
torch>=1.9.0
collections (built-in)
random (built-in)
os (built-in)
```

### Optional (for analysis)
```txt
matplotlib>=3.3.0
pandas>=1.3.0
jupyter>=1.0.0
```

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/VipulB05/Team2_MLHackathon.git
cd Team2_MLHackathon
```

### 2. Set Up Python Environment

#### Option A: Using pip
```bash
# Create virtual environment (recommended)
python -m venv hangman_env

# Activate virtual environment
# On Windows:
hangman_env\Scripts\activate
# On macOS/Linux:
source hangman_env/bin/activate

# Install dependencies
pip install numpy torch
```

#### Option B: Using conda
```bash
conda create -n hangman python=3.9
conda activate hangman
conda install numpy pytorch -c pytorch
```

### 3. Verify Installation
```bash
python -c "import numpy; import torch; print('Setup successful!')"
```

---

## Quick Start

### Run the Complete Notebook

1. **Open Jupyter Notebook:**
   ```bash
   jupyter notebook ml-hackathon-hmm.ipynb
   ```

2. **Run All Cells:**
   - Cell 1-7: Train HMM and evaluate pure statistical baseline
   - Cell 8-14: Train DQN agent (5000 episodes, ~10-15 minutes)
   - Cell 15: Evaluate hybrid HMM+DQN agent
   - Cell 16: Interactive demo

### Quick Evaluation with Pre-trained Model

If you have a saved `dqn_hangman_model.pth`:

```python
# Load the model
agent.policy_net.load_state_dict(torch.load("dqn_hangman_model.pth"))
agent.policy_net.eval()

# Run evaluation (Cell 15)
```

### Interactive Demo

```python
# In Cell 16 - Interactive Demo
# Enter a word when prompted (e.g., "PYTHON", "ALGORITHM")
# Watch the agent solve it step-by-step with decision explanations
```

---

## Project Structure

```
Team2_MLHackathon/
├── README.md                          # This file
├── ml-hackathon-hmm.ipynb            # Main notebook (HMM + DQN implementation)
├── Team2_MLHackathon.pdf             # Project report
├── Problem_Statement.pdf             # Hackathon problem statement
├── Data/
│   └── Data/
│       ├── corpus.txt                # 50K training words
│       └── test.txt                  # 2K evaluation words
└── analysis/
    ├── analyze_data.py               # Performance analysis scripts
    ├── stats.json                    # Evaluation statistics
    └── figures/                      # Performance visualizations
```

---

## Usage

### Training from Scratch

#### 1. Train HMM (Statistical Model)
```python
# In notebook cells 1-4
words_by_length = load_corpus("Data/Data/corpus.txt")
hmm_models = train_hmm_models(words_by_length)
oracle = HMMOracle(hmm_models)
```

#### 2. Evaluate Pure HMM Baseline
```python
# Cell 6 - Provides baseline performance
# Expected: ~30-35% win rate, -50K to -48K score
```

#### 3. Train DQN Agent
```python
# Cells 9-14
# Training hyperparameters:
NUM_EPISODES = 5000
LEARNING_RATE = 0.0001
EPS_START = 0.3, EPS_END = 0.01
BUFFER_CAPACITY = 10000
BATCH_SIZE = 128

# Training time: ~10-15 minutes on CPU, ~3-5 minutes on GPU
```

#### 4. Evaluate Hybrid Agent
```python
# Cell 15 - Hybrid HMM+DQN evaluation
# Expected: Similar or slightly better than pure HMM
```

---

## Evaluation & Scoring

### Scoring Formula

```
Final Score = (Success Rate × 2000) - (Total Wrong Guesses × 5) - (Total Repeated Guesses × 2)
```

**Components:**
- **Success Rate**: % of 2000 games won (×2000 weight)
- **Wrong Guesses**: Incorrect letter guesses (×5 penalty)
- **Repeated Guesses**: Already-guessed letters (×2 penalty)

### Example Scoring

**Good Performance:**
```
Wins: 662/2000 (33.1%)
Wrong Guesses: 10,088 (avg 5.04/game)
Repeated Guesses: 0
Score: 662 - 50,440 - 0 = -49,778
```

**Excellent Performance:**
```
Wins: 700/2000 (35%)
Wrong Guesses: 9,500 (avg 4.75/game)
Repeated Guesses: 0
Score: 700 - 47,500 - 0 = -46,800
```

---

## Results

### Performance Summary

| Agent | Win Rate | Avg Wrong | Final Score |
|-------|----------|-----------|-------------|
| Pure HMM (Baseline) | 33.1% | 5.04 | -49,778 |
| HMM + DQN (99:1) | 33.5% | 4.98 | -49,230 |

**Best Performance:**
- **Win Rate:** 33.3%
- **Score:** -50,441
- **Approach:** HMM with hierarchical backoff strategy

---

## Troubleshooting

### Common Issues

#### 1. File Not Found Error
```python
# Check file exists
import os
print(os.path.exists("Data/Data/corpus.txt"))

# Use absolute path if needed
CORPUS_PATH = r"C:\path\to\Team2_MLHackathon\Data\Data\corpus.txt"
```

#### 2. CUDA Out of Memory
```python
# Force CPU usage
device = torch.device("cpu")

# Or reduce batch size
BATCH_SIZE = 64  # Instead of 128
```

#### 3. Slow Training
```python
# Reduce episodes
NUM_EPISODES = 2000  # Instead of 5000

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

#### 4. Import Errors
```bash
pip install numpy torch
# Or with CUDA support:
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

---

## License

This project is submitted as part of the ML Hackathon coursework.

---

**Last Updated:** November 2025 
