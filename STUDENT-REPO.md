# Student Repository Boundary

This document defines what goes into the student-facing repository and what stays instructor-only.

## Build

```bash
./scripts/build-student-repo.sh /path/to/student-repo
```

## What Students Get

| Path                                   | Content                                                                            |
| -------------------------------------- | ---------------------------------------------------------------------------------- |
| `data/`                                | The course datasets. Standard ones, such as MNIST, are downloaded by the exercises |
| `modules/mlfpNN/readings/`             | `deck.pdf`, `textbook.pdf`, `notes.pdf`                                            |
| `modules/mlfpNN/local/`                | Exercise `.py` files with blanks                                                   |
| `modules/mlfpNN/colab-selfcontained/`  | Exercise `.ipynb` notebooks with blanks, for Colab                                 |
| `modules/mlfpNN/solutions/`            | Exercise solutions, to read after an attempt                                       |
| `modules/mlfpNN/assessment/`           | The tasks only: `problem.md`, `starter.py`, and data files that a task needs       |
| `modules/mlfp05/quiz/`                 | The quiz notebook, `quiz_harness.py` and a `README.md` without answers             |
| `modules/mlfp05/diagnostic-reference/` | Example diagnostic plots and reports                                               |
| `shared/`                              | Python files that the exercises import                                             |
| `pyproject.toml`, `uv.lock`            | Dependencies and their exact versions                                              |
| `.python-version`                      | Python version that `uv` uses                                                      |
| `.env.example`                         | Environment template                                                               |
| `.gitignore`                           | Files that git ignores                                                             |
| `LICENSE`                              | Apache 2.0                                                                         |
| `README.md`                            | Student README, copied from `README-student.md`                                    |

## What Students Do NOT Get

| Path                                                        | Why                                           |
| ----------------------------------------------------------- | --------------------------------------------- |
| `modules/mlfpNN/assessment/`: solutions, graders, README    | They contain or reveal the answers            |
| `modules/mlfpNN/quiz/INSTRUCTOR.md` and `*_solutions.ipynb` | Quiz answers and grading guide                |
| `modules/mlfpNN/colab-selfcontained-solutions/`             | Instructor notebooks                          |
| `modules/mlfpNN/lessons/`, `index.html`                     | HTML pages per lesson and their index         |
| `modules/mlfpNN/deck.html`, `deck.pdf`                      | Deck source; students get `readings/deck.pdf` |
| `modules/mlfpNN/textbook.md`, `speaker-notes.md`            | Sources; students get the PDFs in `readings/` |
| `modules/mlfpNN/README.md`, `modules/assets/`               | Module overview and deck styles               |
| `specs/`                                                    | Curriculum specifications                     |
| `scripts/`, `tests/`                                        | Build scripts and test suite                  |
| `workspaces/`, `.claude/`                                   | Workspace state and agent configurations      |
| `textbook/`, `typescript/`, `docs/`                         | Other sources and developer documentation     |

## Exercise Import Pattern

Exercises and solutions import their helper code from `shared/`:

- Data loading: `from shared import MLFPDataLoader`
- Helpers for one exercise: `from shared.mlfpNN.ex_N import ...`

## PDF Generation

PDFs must be generated before building the student repo:

- `deck.pdf` — print deck.html to PDF (or use existing in `pdf/decks/`)
- `textbook.pdf` — render textbook.md to PDF (or use existing in `pdf/textbooks/`)
- `notes.pdf` — render speaker-notes.md to PDF (or use existing in `pdf/notes/`)

Place all PDFs in `modules/mlfpNN/readings/` before running the build script.
