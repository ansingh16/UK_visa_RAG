## Judge vs human labels (dev sample)

| label                  |   n |   agreement |   kappa |   human rate |   machine rate |
|:-----------------------|----:|------------:|--------:|-------------:|---------------:|
| correct 3-way          |  42 |        0.6  |    0.25 |         0.5  |           0.81 |
| correct yes vs not yes |  42 |        0.64 |    0.29 |         0.5  |           0.81 |
| faithful               |  42 |        0.55 |   -0.02 |         0.57 |           0.88 |
| declined               |  42 |        0.98 |    0.94 |         0.24 |           0.26 |


### Agreement by question type

| type          |   n |   correct 3-way |   correct yes vs not yes |   faithful |   declined |
|:--------------|----:|----------------:|-------------------------:|-----------:|-----------:|
| exact_term    |   8 |            1    |                     1    |       0.88 |       1    |
| multi_section |   6 |            0.33 |                     0.33 |       0.67 |       1    |
| numeric       |  10 |            0.6  |                     0.6  |       0.3  |       1    |
| out_of_scope  |   8 |            0.62 |                     0.75 |       0.62 |       0.88 |
| paraphrase    |  10 |            0.4  |                     0.5  |       0.4  |       1    |