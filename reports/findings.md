# Findings

Written by `make pipeline`. Do not edit by hand. Money is in thousand dollars. MAE is the average error per category and month, and WAPE is that error as a share of sales.

## Model comparison

Models and settings were chosen on 13 twelve-month backtests ending by December 2012. Scores on 2013 play no part in the choice.

| Model | Setting | Selection MAE | Test MAE | Test RMSE | Test WAPE | Test bias |
| --- | --- | --- | --- | --- | --- | --- |
| **Last year plus average growth** (chosen) | default | 67 | 80 | 109 | 4.3% | +0.9% |
| Gradient boosting | trees=10 | 81 | 77 | 108 | 4.1% | -0.7% |
| Holt-Winters | default | 99 | 94 | 133 | 5.0% | -3.6% |
| Average of three | default | 101 | 76 | 103 | 4.1% | -1.2% |
| SARIMA | default | 110 | 106 | 167 | 5.7% | -4.6% |
| Calendar ridge + drivers | alpha=3.0 | 122 | 82 | 116 | 4.4% | -1.0% |
| Calendar ridge | alpha=10.0 | 126 | 87 | 126 | 4.7% | +1.0% |
| Same month last year | default | 135 | 120 | 178 | 6.4% | -6.2% |
| Last year plus growth | default | 136 | 87 | 126 | 4.7% | -1.5% |
| Calendar ridge + drivers known in advance | alpha=3.0 | 142 | 87 | 123 | 4.7% | +0.9% |

"Calendar ridge + drivers known in advance" uses the real future economy and weather. Nobody has those in advance, so it could not be chosen. It shows what perfect knowledge of them would add.

Last year plus average growth changes the 2013 average error by -40 against "Same month last year" (95% interval -76 to -2, resampling whole months). The interval excludes zero.

### By category, 2013

| Category | MAE | Baseline MAE | WAPE | Bias |
| --- | --- | --- | --- | --- |
| Women | 143 | 242 | 4.0% | +0.3% |
| Men | 38 | 40 | 5.2% | +2.3% |
| Other | 58 | 74 | 4.8% | +1.8% |

### By distance, selection period

| Months ahead | WAPE |
| --- | --- |
| 1-3 | 3.0% |
| 4-6 | 3.2% |
| 7-9 | 4.0% |
| 10-12 | 5.6% |

## Ranges

The 80% range held 94% of the 35 real values in 2013. Over 13 forecast dates, each using only errors known by then, it held 91%. The ranges are cautious on purpose, because three years of past errors are too few to justify tight ones.

## Forecast by quarter, with 80% ranges

| Quarter | Women | Men | Other |
| --- | --- | --- | --- |
| 2014Q1 | 9,503 (8,912 to 10,133) | 1,970 (1,848 to 2,101) | 3,774 (3,539 to 4,024) |
| 2014Q2 | 12,215 (11,456 to 13,025) | 2,296 (2,153 to 2,448) | 3,899 (3,657 to 4,158) |
| 2014Q3 | 11,323 (10,619 to 12,073) | 2,158 (2,024 to 2,301) | 3,725 (3,493 to 3,971) |
| 2014Q4 | 13,153 (12,335 to 14,025) | 2,856 (2,678 to 3,045) | 4,240 (3,976 to 4,521) |
| Year | 46,194 (44,129 to 48,355) | 9,279 (8,865 to 9,714) | 15,637 (14,938 to 16,369) |

## Where the data comes from, and a real test on 2014

Each category compared with US Census sales of all clothing stores of that kind, 2009 to 2013. Census reports in million dollars, while the competition file says thousand. Where the ratio is almost constant, the two are the same series, and Census sales for 2014 can score the forecast. No model or setting was changed after seeing them.

| Category | Correlation | Ratio to Census | 2014 WAPE | Baseline WAPE | Year total | Baseline year total | Held by range |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Women | 0.9273 | 0.73 to 1.16 | n/a | n/a | n/a | n/a | n/a |
| Men | 0.9986 | 0.99 to 1.03 | 4.4% | 4.9% | +2.3% | -4.4% | 92% |
| Other | 0.9997 | 1.08 to 1.09 | 7.4% | 7.4% | -0.0% | -6.6% | 67% |

## Growth on the year before, using months known in both years

| Year | Women | Men | Other |
| --- | --- | --- | --- |
| 2010 | +25.6% | -0.5% | +3.1% |
| 2011 | +8.4% | +7.8% | +8.5% |
| 2012 | +3.4% | +4.5% | +8.8% |
| 2013 | +7.3% | +4.3% | +4.9% |

## Easter timing

Change in a month's sales when all pre-Easter shopping falls in it.

| Category | Effect | 95% interval | Adjusted p |
| --- | --- | --- | --- |
| Women | +2.3% | -3.6% to +8.6% | 0.890 |
| Men | +5.9% | +0.8% to +11.1% | 0.069 |
| Other | +1.8% | -5.5% to +9.7% | 0.890 |

## Economy and weather

Correlation with sales. Shared trends inflate the first column. These are associations, not causes.

| Driver | Levels | Change on a year earlier | Adjusted p (change) |
| --- | --- | --- | --- |
| real gdp | +0.64 | -0.02 | 1.000 |
| cpi | +0.62 | +0.21 | 0.714 |
| unemployment | -0.49 | +0.00 | 1.000 |
| wages | +0.61 | -0.29 | 0.059 |
| cotton price | +0.11 | +0.11 | 0.814 |
| temperature | -0.02 | +0.07 | 1.000 |
| precipitation | -0.00 | +0.17 | 0.714 |
