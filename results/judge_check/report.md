## Answers on the dev set, graded with reference labels

Labels by Claude (claude-opus-5-5), blind to prompt and judge; see results/judge_check/README.md for the procedure.

| prompt   | correct (labels)   | at least partly correct (labels)   | faithful (labels)   | cites a gold section   | declines out-of-scope (rule)   | wrongly declines answerable (rule)   |
|:---------|:-------------------|:-----------------------------------|:--------------------|:-----------------------|:-------------------------------|:-------------------------------------|
| baseline | 0.47 [0.24, 0.71]  | 0.53 [0.29, 0.76]                  | 0.35 [0.12, 0.59]   | 0.47 [0.24, 0.71]      | 0.50 [0.00, 1.00]              | 0.00 [0.00, 0.00]                    |
| decline  | 0.47 [0.24, 0.71]  | 0.65 [0.41, 0.88]                  | 0.76 [0.53, 0.94]   | 0.12 [0.00, 0.29]      | 1.00 [1.00, 1.00]              | 0.29 [0.12, 0.53]                    |


### Answerable questions where the system attempted an answer

| prompt   |   answers attempted | faithful among attempted   | correct among attempted   |
|:---------|--------------------:|:---------------------------|:--------------------------|
| baseline |                  17 | 0.35 [0.12, 0.59]          | 0.47 [0.24, 0.71]         |
| decline  |                  12 | 0.67 [0.42, 0.92]          | 0.67 [0.42, 0.92]         |


## Prompt change: decline vs baseline (paired, labels)

| metric             | items          |   n |   baseline |   decline | diff [95% CI]        |      p |
|:-------------------|:---------------|----:|-----------:|----------:|:---------------------|-------:|
| correct (labels)   | all answerable |  17 |       0.47 |      0.47 | 0.00 [-0.18, 0.18]   | 1      |
| correct (labels)   | exact_term     |   4 |       1    |      1    | 0.00 [0.00, 0.00]    | 1      |
| correct (labels)   | multi_section  |   3 |       0    |      0.33 | 0.33 [0.00, 1.00]    | 1      |
| correct (labels)   | numeric        |   5 |       0.6  |      0.4  | -0.20 [-0.60, 0.00]  | 1      |
| correct (labels)   | paraphrase     |   5 |       0.2  |      0.2  | 0.00 [0.00, 0.00]    | 1      |
| faithful           | all answerable |  17 |       0.35 |      0.76 | 0.41 [0.18, 0.65]    | 0.014  |
| faithful           | exact_term     |   4 |       0.75 |      1    | 0.25 [0.00, 0.75]    | 1      |
| faithful           | multi_section  |   3 |       0    |      1    | 1.00 [1.00, 1.00]    | 0.2499 |
| faithful           | numeric        |   5 |       0.4  |      0.6  | 0.20 [0.00, 0.60]    | 1      |
| faithful           | paraphrase     |   5 |       0.2  |      0.6  | 0.40 [0.00, 0.80]    | 0.5012 |
| declined (rule)    | out-of-scope   |   4 |       0.5  |      1    | 0.50 [0.00, 1.00]    | 0.5033 |
| declined (rule)    | all answerable |  17 |       0    |      0.29 | 0.29 [0.12, 0.53]    | 0.0594 |
| cites gold section | all answerable |  17 |       0.47 |      0.12 | -0.35 [-0.65, -0.06] | 0.0692 |
| cites gold section | exact_term     |   4 |       1    |      0.25 | -0.75 [-1.00, -0.25] | 0.2558 |
| cites gold section | multi_section  |   3 |       0    |      0.33 | 0.33 [0.00, 1.00]    | 1      |
| cites gold section | numeric        |   5 |       0.4  |      0    | -0.40 [-0.80, 0.00]  | 0.4998 |
| cites gold section | paraphrase     |   5 |       0.4  |      0    | -0.40 [-0.80, 0.00]  | 0.5074 |


## How far the automatic checks agree with the labels

correct: llama3:8b judge; faithful: grounding rule; declined: refusal rule.

| label                  |   n |   agreement |   kappa |   human rate |   machine rate |
|:-----------------------|----:|------------:|--------:|-------------:|---------------:|
| correct 3-way          |  42 |        0.6  |    0.25 |         0.5  |           0.81 |
| correct yes vs not yes |  42 |        0.64 |    0.29 |         0.5  |           0.81 |
| faithful               |  42 |        0.55 |   -0.02 |         0.57 |           0.88 |
| declined               |  42 |        0.98 |    0.94 |         0.24 |           0.26 |