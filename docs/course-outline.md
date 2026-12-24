# ML Foundations for Professionals (MLFP): Course Outline

MLFP is an open-source course in machine learning (ML) from Terrene Open Academy. It starts with your first line of Python and ends with a language-model application that runs behind access controls. The practical work uses the Kailash Python SDK, an open-source toolkit from the Terrene Foundation.

|                      |                                                             |
| -------------------- | ----------------------------------------------------------- |
| **Length**           | 6 modules of 8 lessons: 48 lessons, about 192 contact hours |
| **Certificates**     | Foundation (Modules 1-4) and Advanced (Modules 5-6)         |
| **Exercise formats** | Python files for VS Code, or notebooks for Google Colab     |
| **Accounts**         | No exercise needs an API key                                |
| **Licence**          | Apache 2.0                                                  |

---

## Who the course is for

The course is for working professionals, including people from fields such as finance, healthcare, logistics and operations. You do not need a technical background.

Each concept is taught at three depths, and the slides mark which is which:

- **Foundations**: the idea in plain language, for beginners.
- **Theory**: the mathematics, step by step.
- **Advanced**: research results, for readers with a postgraduate background.

## Prerequisites

You do not need to know Python, statistics, machine learning or Kailash before Module 1. The modules build on each other, so take them in order. If you start later, you need the content of the earlier modules. Module 5, for example, assumes that you can already train a small neural network (Lesson 4.8).

The exercises give you less code as you progress. Module 1 provides about 70% of the code, and each module provides about 10 points less, down to about 20% in Module 6.

---

## The six modules

### Module 1: Machine Learning Data Pipelines and Visualisation Mastery with Python

You learn Python by working with data from the first lesson.

| Lesson | Title                                 | What you learn                                                                   |
| ------ | ------------------------------------- | -------------------------------------------------------------------------------- |
| 1.1    | Your First Data Exploration           | Variables, data types and text output; load a table with Polars and summarise it |
| 1.2    | Filtering and Transforming Data       | True/false conditions; filter, select, sort and add columns                      |
| 1.3    | Functions and Aggregation             | Functions, loops, lists and dictionaries; statistics per group                   |
| 1.4    | Joins and Multi-Table Data            | `if`/`else`, imports, and how to combine tables on a shared column               |
| 1.5    | Window Functions and Trends           | Rolling averages and year-on-year change                                         |
| 1.6    | Data Visualisation                    | Choose the right chart, and design it so that it is clear and honest             |
| 1.7    | Automated Data Profiling              | Find missing values, skew and duplicates automatically; handle errors            |
| 1.8    | Data Pipelines and End-to-End Project | Clean data, read from web APIs, and build a pipeline from raw data to report     |

### Module 2: Statistical Mastery for Machine Learning and Artificial Intelligence (AI) Success

You learn how sure you can be of a number, and how to test a claim with data.

| Lesson | Title                                              | What you learn                                                                      |
| ------ | -------------------------------------------------- | ----------------------------------------------------------------------------------- |
| 2.1    | Probability and Bayesian Thinking                  | Conditional probability, Bayes' theorem, common distributions                       |
| 2.2    | Parameter Estimation and Inference                 | Samples and populations, confidence intervals, maximum likelihood                   |
| 2.3    | Bootstrapping and Hypothesis Testing               | Resampling, p-values, statistical power, corrections for many tests                 |
| 2.4    | A/B Testing and Experiment Design                  | Plan an experiment, choose its size, and check that the groups are valid            |
| 2.5    | Linear Regression                                  | Fit a line, interpret and test its coefficients, encode categories                  |
| 2.6    | Logistic Regression and Classification Foundations | Predict yes/no outcomes, read odds ratios, compare groups with ANOVA                |
| 2.7    | CUPED and Causal Inference                         | Reduce noise with pre-experiment data; estimate effects without a random experiment |
| 2.8    | Capstone: Statistical Analysis Project             | A full analysis, with features stored so that no future data leaks in               |

### Module 3: Supervised Machine Learning for Building and Deploying Models

You train models that predict a known outcome, then prepare them for production.

| Lesson | Title                                                             | What you learn                                                                           |
| ------ | ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| 3.1    | Feature Engineering, ML Pipeline, and Feature Selection           | Create useful input columns, choose the best ones, and avoid data leakage                |
| 3.2    | Bias-Variance, Regularisation, and Cross-Validation               | Why models overfit, and how to control and measure it                                    |
| 3.3    | The Complete Supervised Model Zoo                                 | Support vector machines, nearest neighbours, Naive Bayes, decision trees, random forests |
| 3.4    | Gradient Boosting Deep Dive                                       | AdaBoost, XGBoost, LightGBM and CatBoost                                                 |
| 3.5    | Model Evaluation, Imbalance, and Calibration                      | Choose a metric, handle rare classes, and make predicted probabilities reliable          |
| 3.6    | Interpretability and Fairness                                     | Explain predictions with SHAP, LIME and ALE; measure fairness between groups             |
| 3.7    | Workflow Orchestration, Model Registry, and Hyperparameter Search | Automate training, tune settings, and keep versions of models                            |
| 3.8    | Production Pipeline: DataFlow, Drift, and Deployment              | Store results in a database, detect changed data, and write a model card                 |

### Module 4: Unsupervised Machine Learning and Advanced Techniques for Insights

You find patterns in data that has no labels, then build your first neural network.

| Lesson | Title                                                                      | What you learn                                                                                     |
| ------ | -------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| 4.1    | Clustering                                                                 | K-means, hierarchical, density-based and spectral clustering; judge the clusters                   |
| 4.2    | EM Algorithm and Gaussian Mixture Models                                   | Clusters with probabilities; write the EM algorithm yourself                                       |
| 4.3    | Dimensionality Reduction                                                   | Compress many columns into a few with PCA, t-SNE and UMAP                                          |
| 4.4    | Anomaly Detection and Ensembles                                            | Find unusual records with statistical rules, Isolation Forest and LOF; combine detectors           |
| 4.5    | Association Rules and Market Basket Analysis                               | Find items that are bought together, and use the rules as features                                 |
| 4.6    | NLP: Text to Topics                                                        | Natural language processing (NLP): turn text into numbers; find topics with NMF, LDA and BERTopic  |
| 4.7    | Recommender Systems and Collaborative Filtering                            | Recommend items from similar users, similar items and matrix factorisation                         |
| 4.8    | DL Foundations: Neural Networks, Backpropagation, and the Training Toolkit | Deep learning (DL): build a neural network from scratch, then add the standard training techniques |

### Module 5: Deep Learning and Machine Learning Mastery in Vision and Transfer Learning

You build one family of deep learning models in each lesson.

| Lesson | Title                                 | What you learn                                                                  |
| ------ | ------------------------------------- | ------------------------------------------------------------------------------- |
| 5.1    | Autoencoders                          | Compress and rebuild data; remove noise; generate new samples with a VAE        |
| 5.2    | CNNs and Computer Vision              | Classify images with convolutional networks and ResNet blocks                   |
| 5.3    | RNNs and Sequence Models              | LSTM, GRU and attention for time series and text                                |
| 5.4    | Transformers                          | Build self-attention from scratch; fine-tune BERT to classify text              |
| 5.5    | Generative Models: GANs and Diffusion | Train GANs, recognise their typical failures, and see how diffusion models work |
| 5.6    | Graph Neural Networks                 | Learn from connected data with GCN, GraphSAGE, GAT and GIN                      |
| 5.7    | Transfer Learning                     | Adapt a pre-trained model to a new task, export it to ONNX and serve it         |
| 5.8    | Reinforcement Learning                | Learn from rewards with DQN, PPO, A2C, DDPG and SAC                             |

### Module 6: Machine Learning with Language Models and Agentic Workflows

You build, adapt and govern applications that use large language models (LLMs).

| Lesson | Title                                                        | What you learn                                                                                                      |
| ------ | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| 6.1    | LLM Fundamentals, Prompt Engineering, and Structured Output  | How LLMs work, prompting techniques, and output in a fixed structure                                                |
| 6.2    | LLM Fine-tuning: LoRA, Adapters, and the Technique Landscape | Write LoRA and adapter layers yourself; compare ten techniques; merge models                                        |
| 6.3    | Preference Alignment: DPO and GRPO                           | Train a model on human preferences, then evaluate it with another LLM as judge                                      |
| 6.4    | RAG Systems                                                  | Retrieval-augmented generation (RAG): answer questions from a set of documents; split, search, re-rank and evaluate |
| 6.5    | AI Agents: ReAct, Tool Use, and Function Calling             | Build agents that reason, call tools and stay within a budget                                                       |
| 6.6    | Multi-Agent Orchestration and MCP                            | Coordinate several agents, give them memory, and share tools through the Model Context Protocol (MCP)               |
| 6.7    | AI Governance Engineering                                    | Write and test access rules, spending limits and audit trails in code                                               |
| 6.8    | Capstone: Full Production Platform                           | Deploy a governed assistant with access tokens, rate limits and drift monitoring                                    |

---

## Where each Kailash package appears

You start with ready-made tools from `kailash-ml` and meet the other packages when you need them. Lessons 1.1-1.5 use only Python and Polars. The table shows what the exercises use.

| Package                           | Purpose                                                     | Lessons                                  |
| --------------------------------- | ----------------------------------------------------------- | ---------------------------------------- |
| `kailash-ml`                      | Data profiling, training, tracking and monitoring of models | 1.6 to 5.8, and 6.8                      |
| `kailash-dataflow`                | Database storage                                            | 2.8 (behind the feature store), 3.7, 3.8 |
| `kailash` (Core SDK)              | Workflows, database connections and access control          | Connections from 3.1; workflows in 3.7; access tokens and rate limits in 6.8 |
| `kailash-kaizen`, `kaizen-agents` | LLM calls, structured output and agents                     | 6.1, 6.3 to 6.8                          |
| `kailash-align`                   | Fine-tuning and alignment of language models                | 6.2, 6.3, 6.8                            |
| `kailash-mcp`                     | Tools that agents can call through MCP                      | 6.6                                      |
| `kailash-pact`                    | Governance: roles, limits and access rules                  | 6.7, 6.8                                 |
| `kailash-nexus`                   | Deployment as an API, a command-line tool and an MCP tool   | 6.8                                      |

These are the main `kailash-ml` tools in the exercises, by module:

- **Module 1**: `ModelVisualizer`, `DataExplorer`, `PreprocessingPipeline`
- **Module 2**: `ExperimentTracker`, `FeatureStore`
- **Module 3**: `FeatureEngineer`, `TrainingPipeline`, `EnsembleEngine`, `ModelExplainer`, `HyperparameterSearch`, `ModelRegistry`, `DriftMonitor`
- **Module 4**: `ClusteringEngine`, `AutoMLEngine`, `DimReductionEngine`, `AnomalyDetectionEngine`, `EnsembleEngine`, `OnnxBridge`
- **Module 5**: training diagnostics, `ModelRegistry`, `OnnxBridge`, `InferenceServer`

The exercises also use standard open-source libraries, such as Polars for data, scikit-learn for classical models and PyTorch for deep learning.

---

## Delivery formats

Every exercise comes in two formats with the same tasks and hints.

| Format                      | Where                                 | What you need                                    |
| --------------------------- | ------------------------------------- | ------------------------------------------------ |
| **VS Code** (`.py`)         | `modules/mlfpNN/local/`               | The installation below, and a graphics card for some exercises in Modules 5 and 6 |
| **Google Colab** (`.ipynb`) | `modules/mlfpNN/colab-selfcontained/` | A browser and a Google account                   |

The Colab notebooks install their own packages and bring their helper files with them. In Modules 5 and 6, some exercises take hours without a graphics card. In Colab, choose a T4 graphics card for these modules. If your own computer has no graphics card, use Colab for them.

To read and to teach, each module has:

- a slide deck and a textbook chapter, as web pages for each lesson and as PDF files in `modules/mlfpNN/readings/`;
- for instructors, speaker notes with timing for each slide, also as web pages and a PDF file, and complete solutions in both formats.

## Data

- **Course datasets** are in the `data/` folder. Most of the tables are synthetic: they are modelled on real situations, many of them in Singapore, such as resale flat prices, taxi trips, credit scoring and hospital records. Many contain planted errors for you to find. Do not use them to draw conclusions about the real world.
- **Public datasets**, such as CIFAR-10 images and IMDB film reviews, are used in some exercises of Modules 4-6. The exercise downloads them the first time you run it.
- **Loading** works the same way in both formats, through `MLFPDataLoader`. If a course file is not on your machine, it is downloaded from GitHub.

---

## Assessment

| Component                | Weight | What you do                                                                                    |
| ------------------------ | ------ | ---------------------------------------------------------------------------------------------- |
| **Module tests**         | 20%    | One test at the end of each module                                                             |
| **Individual portfolio** | 35%    | Choose a course dataset and build a documented, production-ready ML system with it             |
| **Team capstone**        | 35%    | Build a working system with at least 3 Kailash packages, in a team of 3-4, and present it live |
| **Peer review**          | 10%    | Write a review of another team's capstone                                                      |

**Module tests.** Each test has 4 or 5 practical coding tasks, takes 3 hours and gives 100 marks. You may use documentation, but not AI assistants. The tasks are graded automatically. Module 5 also has a 90-minute quiz with five questions, in Colab.

**Portfolio.** You submit code and a report of 15-25 pages. It covers data analysis, features, a comparison of at least three models, explanation of predictions, calibration, drift monitoring and a model card.

**Capstone.** The system must have a data pipeline, a model lifecycle, a deployed API, and either governance or agents. The presentation is a 15-minute demo and 10 minutes of questions.

The full instructions and grading rubrics are in [`docs/assessment/`](assessment/). The module tests are in `modules/mlfpNN/assessment/`.

## Certificates

| Certificate                | Modules | Lessons | Contact hours |
| -------------------------- | ------- | ------- | ------------- |
| **Foundation Certificate** | 1-4     | 32      | about 128     |
| **Advanced Certificate**   | 5-6     | 16      | about 64      |

---

## Installation

You need this only for the VS Code format. First install these free tools:

- [Git](https://git-scm.com/downloads), which downloads the course;
- [Git LFS](https://git-lfs.com), which Git needs to download the PDF files;
- [uv](https://docs.astral.sh/uv/), which installs the Python packages. It also downloads Python 3.13 if you do not have it.

```bash
# Get the course
git lfs install
git clone https://github.com/terrene-foundation/mlfp.git
cd mlfp

# Install all packages for all six modules
uv venv
uv sync

# Copy the settings. You can use this file as it is
cp .env.example .env

# Check the installation
uv run python -c "from kailash_ml import DataExplorer; print('Setup complete!')"
```

For Module 6, also install [Ollama](https://ollama.com/download), a free program that runs language models on your own computer. The Colab notebooks install it for you.

The [setup guide](setup-guide.md) explains the Ollama models, Colab, and what to do if something fails.
