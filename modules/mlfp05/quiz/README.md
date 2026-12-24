# MLFP05 Quiz — Deep Learning Mastery

In this quiz you **build** deep networks, **diagnose** one that does not learn, and **fix** another one. You need a free Colab T4 graphics card and about 90 minutes.

## Questions

There are five questions. Each one is pass or fail.

| #   | What you do                       | Dataset             | You pass when                                                         | Time      |
| --- | --------------------------------- | ------------------- | --------------------------------------------------------------------- | --------- |
| 1   | Build a multi-layer perceptron    | MNIST               | test accuracy ≥ 0.95                                                  | 10 min    |
| 2   | Build a convolutional classifier  | MNIST               | test accuracy ≥ 0.97                                                  | 15 min    |
| 3   | Build an LSTM for a sequence      | generated sequences | test accuracy ≥ 0.85                                                  | 10 min    |
| 4   | Find out why a CNN does not learn | MNIST               | your text names the cause, what it does, and a replacement            | 10 min    |
| 5   | Improve a network until it passes | Fashion-MNIST       | `dead_neurons` and `loss_trend` are HEALTHY, and test accuracy ≥ 0.82 | 30–45 min |

- **5 of 5**: you pass.
- **4 of 5**: you pass on condition that your instructor reviews the question you failed.

Questions 4 and 5 use the DL Diagnostics tools. The first part of the Module 5 slide deck, before Lesson 5.1, explains them.

## How to Run

1. Open [Google Colab](https://colab.research.google.com), sign in, choose **Upload notebook**, and choose `mlfp05_quiz.ipynb` from this folder.
2. Choose **Runtime → Change runtime type → T4 GPU**.
3. Run the first three cells. They install the packages and load the quiz functions. You do not need any other file.
4. Work through the questions from top to bottom.
5. In question 5, change your model and train it again as often as you need.
6. Run the last cell. It prints your score.
7. Save the notebook with its results in your copy of the course repository. Then commit and push it.

## How Grading Works

After each question, a cell checks your work. It prints PASS or FAIL and the reason. The checks are in `quiz_harness.py`, and the notebook has a copy of them. Do not change the cells marked DO NOT EDIT.

In question 5, `gradient_flow` is only information. It can stay CRITICAL when your model is good.
