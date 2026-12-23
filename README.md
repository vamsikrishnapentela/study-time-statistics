# Week 02 — Mathematics & Statistics for Machine Learning

A runnable mini-lab covering descriptive statistics, vector operations, covariance/correlation, gradient descent, an outlier experiment, and a zero-standard-deviation edge case.

## Project structure

```text
week-02-study-time-statistics/
├── README.md
├── requirements.txt
├── src/
│   └── study_time_statistics.py
├── walkthrough/
│   └── reproduce_walkthrough.py
└── outputs/
    ├── run_output.txt
    ├── walkthrough_output.txt
    ├── study_data.csv
    └── loss_vs_iteration.png
```

## Requirements

- Python 3.10+
- NumPy
- Matplotlib

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the independent practical task

From this folder:

```bash
python src/study_time_statistics.py
```

The script prints the actual calculations and saves:
- `outputs/study_data.csv`
- `outputs/loss_vs_iteration.png`

## Reproduce the walkthrough

```bash
python walkthrough/reproduce_walkthrough.py
```

**Input provenance / limitation:** The assignment message supplied the eight-value example used here (study hours `[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]` and quiz marks `[42, 48, 55, 62, 68, 74, 81, 88]`). These are synthetic, self-created example observations, not real student records and not an external dataset. The actual Sheet 3 file/code was not attached, so this walkthrough folder reproduces the prompt's supplied example rather than claiming to reproduce unseen Sheet 3 inputs. Replace the arrays if your Sheet 3 uses different values.

## Calculation conventions

- Mean: arithmetic average.
- Median: middle value after sorting.
- Population variance and standard deviation: `ddof=0`, dividing by `N`.
- Sample variance and standard deviation: `ddof=1`, dividing by `N-1`.
- Covariance: sample covariance (`ddof=1`).
- Correlation: Pearson correlation coefficient.
- Dot product example: `[1, 2, 3] · [4, 5, 6]`.

## Gradient descent setup

A simple linear model `prediction = w*x + b` is fitted using batch gradient descent and mean squared error. Both features and target values are standardized before training so the learning rates `0.01` and `0.1` can be compared on a stable scale. The loss plot records loss after each update for 300 iterations.

## Key observations

1. The mean and median summarize the centre of the study-hour values; the population and sample variance differ because their denominators are `N` and `N-1`.
2. The larger learning rate (`0.1`) should reduce loss faster than `0.01` for this standardized, well-conditioned example. Compare the printed final losses and the plot rather than assuming every larger learning rate is better.
3. Replacing the final value `5.0` with `25.0` raises the mean and variance substantially, while the median changes much less. The extreme value pulls the mean and inflates squared deviations.
4. A constant vector has standard deviation zero. Pearson correlation divides by the product of standard deviations, so correlation is undefined (`NaN`) in this case; the script handles this without crashing.
5. A positive correlation here describes an association in this small synthetic sample. It does not show that additional study hours caused higher quiz marks.

## Data and dependencies

- Data: synthetic sample values explicitly provided in the assignment prompt; no external file or dataset.
- Dependencies: NumPy and Matplotlib only.
- Generated output files are committed alongside the source so the result can be checked without rerunning the script.
