# Setup Guide

Three ways to run the course materials.

---

## Option 1: Local Python (Recommended)

Best performance, full async support, all Kailash features including Nexus deployment.

### Requirements

- [Git](https://git-scm.com/downloads) and [Git LFS](https://git-lfs.com). Without Git LFS, the PDF files are not downloaded
- Python 3.13. `uv` downloads it if you do not have it
- [uv](https://docs.astral.sh/uv/) package manager
- 4GB+ RAM
- About 9 GB of free disk space for the course files and the Python packages. Module 6 needs
  more, because it also downloads language models

### Setup

```bash
git lfs install
git clone https://github.com/terrene-foundation/mlfp.git
cd mlfp

# Create virtual environment and install dependencies
uv venv
uv sync

# Optional: Jupyter and extra kailash-ml tools. No exercise needs them.
# uv sync --extra full

# Configure environment
cp .env.example .env
# You can use this file as it is. No exercise needs an API key.

# Verify installation
uv run python -c "
import polars as pl
from kailash_ml import DataExplorer
print('Setup complete!')
print(f'polars {pl.__version__}')
"
```

### Running Exercises

```bash
# Fill in the blanks (____) in this exercise, then run it
uv run python modules/mlfp01/local/ex_1.py

# Check that the exercise files are complete (takes a few seconds)
uv run pytest tests/test_student_exercises.py -v
```

---

## Option 2: Jupyter Notebooks

Same as local, but interactive notebook environment.

### Additional Setup

```bash
# Install notebook extras
uv sync --extra notebooks

# Launch Jupyter
uv run jupyter notebook
```

### Running

Open any `.ipynb` file in `modules/mlfp*/colab-selfcontained/`. In the first cell, delete the
line that starts with `!pip install`: `uv sync` has already installed those packages.

---

## Option 3: Google Colab

No local setup required. Runs in browser with free GPU access.

### Setup

1. Open [the course's notebooks in Colab](https://colab.research.google.com/github/terrene-foundation/mlfp)
   and sign in with a Google account. A list of notebooks appears. Choose one from a
   `modules/mlfp*/colab-selfcontained/` folder. For example,
   `modules/mlfp01/colab-selfcontained/ex_1.ipynb` is the first exercise.
   Then choose **File > Save a copy in Drive**. Without a copy, you lose your answers when
   you close the page.
2. Run the first cell. It installs the packages that the notebook needs. The Kailash
   packages have the same versions as in `uv.lock`, because the lessons are checked
   with those versions. Do not remove the version numbers.
3. Run the other cells from top to bottom. You do not need any other file:
   - The cell "Helper files" saves the course's helper files next to the notebook.
   - The exercise downloads its own data. You do not need to connect Google Drive for this.
   - In Module 6, one more cell installs Ollama and downloads the language models that
     the notebook uses. Ollama is a free program that runs language models on the
     machine you work on. You do not need an API key.

### Limitations

- Module 6 exercise 8 starts a web server. In Colab, only the notebook itself can reach it.
- On the free tier you can choose a graphics card (Runtime → Change runtime type → T4 GPU),
  but Colab does not always have one free. Without it, Module 5 trains slowly.
- Session timeout after inactivity

---

## Environment Variables

No module needs an API key. These settings are in `.env.example`, with values that work:

| Variable             | Module | Purpose                                             |
| -------------------- | ------ | --------------------------------------------------- |
| `TOPIC_EMBED_MODEL`  | 4      | Model that compares texts in the BERTopic exercise  |
| `OLLAMA_BASE_URL`    | 6      | Address of the Ollama program                       |
| `OLLAMA_CHAT_MODEL`  | 6      | Language model that answers prompts                 |
| `OLLAMA_EMBED_MODEL` | 6      | Model that turns texts into numbers for searching   |
| `SFT_BASE_MODEL`     | 6      | Small model that you train further in Exercises 2-3 |

For Module 6 on your own computer, install [Ollama](https://ollama.com/download) and
start it. Then download the models once:

```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:0.5b
ollama pull nomic-embed-text
```

---

## Troubleshooting

**polars import error**: Ensure you're using the virtual environment (`uv run` or `source .venv/bin/activate`).

**Data download fails**: The data loader downloads missing files from GitHub into the folder `.data_cache/`. Check your internet connection. Then run the cell again.
