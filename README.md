# Walmart clothing sales forecast

Forecasts twelve months of clothing sales for three categories, with a tested range around each number, so a planner can set budgets and size stock.

**Result:** a simple growth formula won against eight other models. Its average monthly error on 2013 was **4.3% of sales**, against 6.4% for repeating last year. On real 2014 figures, found after the forecast was finished, it got the **yearly totals within 1% and 3%**, but its monthly errors were **about the same** as repeating last year.

**About the data:** this is a Kaggle competition file labelled as Walmart sales. Two of its three categories match US Census sales for *all* American clothing stores, so it should not be read as Walmart's own sales. [See the evidence](#where-the-data-really-comes-from).

![Sales history and 2014 forecast](reports/figures/forecast.png)

## The business problem

A clothing buyer commits to stock and budget months ahead. Ordering too little loses sales in December, and ordering too much ends in markdowns. The buyer needs to know what sales to expect, and how wrong that number could be.

| Question | Answer from the data |
| --- | --- |
| How much will each category sell in 2014? | Women $46.2M, men $9.3M, other $15.6M, in the units the file states |
| How sure is that? | Women: likely between $44.1M and $48.4M |
| When is the peak? | December, at 1.4 to 1.5 times an average month in every category |
| Do the economy, weather or Easter help the forecast? | No clear gain with five years of data |

**Users:** category buyers, inventory planners and finance. **Success criterion, set before building:** beat "same month last year" on a year not used for choosing.

## Main findings

1. **The simplest growth formula was hardest to beat.** Last year's month times average growth had the lowest error in the selection years. On 2013 it came within 6% of the best model.
2. **Knowing the future economy and weather did not help.** Even with their real future values, the regression did no better (87 against 87 without them).
3. **The link between sales and the economy is mostly shared trend.** Sales and GDP correlate at 0.64. Comparing each month with a year earlier, that drops to -0.02.

![Links with sales before and after removing the trend](reports/figures/drivers.png)

### What a planner can do with this

- **Budget** on the expected value, and size stock that cannot be reordered in time on the high end of the range.
- **Build stock for December, then plan for a sharp fall.** Women's sales in January are about 0.7 times an average month.
- **Refresh the forecast during the year.** In the selection years the error was 3.0% one to three months ahead, and 5.6% ten to twelve months ahead.

## Model comparison

Average error per category and month, in thousand dollars. Lower is better.

| Model | Selection years (2011 and 2012) | Test year (2013) |
| --- | --- | --- |
| **Last year plus average growth (chosen)** | **67** | **80** |
| Gradient boosting | 81 | 77 |
| Holt-Winters | 99 | 94 |
| Average of three models | 101 | 76 |
| SARIMA | 110 | 106 |
| Ridge regression with economy and weather | 122 | 82 |
| Ridge regression on the calendar | 126 | 87 |
| Same month last year (baseline) | 135 | 120 |
| Last year plus latest growth | 136 | 87 |

Against the baseline, the chosen model lowers the 2013 error by 40, with a 95% interval of 2 to 76. The gap between the top models on 2013 is too small to rank them.

![2013 test](reports/figures/test_year.png)

The 80% range held 94% of real values in 2013, and 91% across 13 past forecast dates. It is cautious on purpose, because three years of past errors are too few to justify a tight range.

Full tables: [reports/findings.md](reports/findings.md).

### How clean is the 2013 test?

Two decisions followed a first look at 2013, so it is not a perfectly untouched test:

- The chosen formula was added after small boosted trees turned out to be nearly the same thing. It then won on 2011 and 2012 alone.
- The first version of the 80% range held only 54% of the 2013 values, so a more cautious method replaced it.

### The clean test: real 2014 figures

The Census figures for 2014 were only looked at after the forecast was committed, and no model or setting was changed afterwards. They cover the two categories that match the Census. Errors for "Other" leave out October, which has no 2013 value to repeat.

| Category | Monthly error | Repeating last year | Yearly total | Repeating last year | Months inside the 80% range |
| --- | --- | --- | --- | --- | --- |
| Men | 4.4% | 4.9% | +2.3% | -4.4% | 92% |
| Other | 7.4% | 7.4% | 0.0% | -6.6% | 67% |

The average growth rate was about right for the year, but growth was uneven. Other clothing ranged from 3% below to 25% above the year before, month by month. So the forecast suits yearly budgets better than single months, and its range was too narrow for this category.

## Where the data really comes from

| Category | Correlation with Census sales, 2009 to 2013 | File value divided by Census value |
| --- | --- | --- |
| Men | 0.9986 | 0.99 to 1.03 |
| Other | 0.9997 | 1.08 to 1.09 |
| Women | 0.9273 | 0.73 to 1.16 |

The men's and other categories are almost certainly the Census series for men's clothing stores and other clothing stores across the United States. The Census reports them in **million** dollars, while the file says thousand. The women's category is related to its Census series but does not match it, and the files do not explain why.

The method is unaffected, but the amounts describe a national market, not one retailer.

## How it works

```mermaid
flowchart LR
    A[Raw CSV and Excel files] --> B[Load, repair and check]
    B --> C[Seasonality, growth and driver analysis]
    B --> D[13 rolling backtests on 2009 to 2012]
    D --> E[Tune and choose a model]
    E --> F[Score on 2013]
    E --> G[Refit on all months]
    G --> H[(Saved model)]
    H --> I[2014 forecast with ranges]
    F --> J[Findings report]
    C --> J
    I --> J
    H --> K[Dashboard and command line]
```

- **Rolling backtests.** Each one trains on months up to a date and forecasts the next twelve, which is how the model would be used.
- **No facts from the future.** A test changes all later sales, economy and weather values and checks that every model gives the same forecast.
- **Missing sales stay missing.** Ten of 180 values are absent. Models fill gaps from their own training window, and no score counts a filled value.
- **Ranges from real errors.** They use the errors the model made in backtests, widened because overlapping backtests hold few independent errors.

### Data problems repaired on load

| Problem | Repair |
| --- | --- |
| Excel turned "19-Jan" into January 2019 and "31-Oct" into October 1931 | The day is recovered from the last two digits of the year |
| The weather file says 2009 on all eight yearly sheets | The year comes from the sheet name |
| Weather readings use "T" for a trace of rain and "-" for no reading | Read as zero and as missing |
| 85 of 96 advertising values are "?" | Column not used |

### What was wrong with the first version

The July 2024 version was a neural network with 100 and 50 units, trained on 54 months. Its validation error (mean squared error 2,247,731) was about 20 times worse than predicting each category's average (111,368) on the same six months. It also validated on random months, and used 2014 weather and economic data to forecast 2014. Those notebooks are kept in [notebooks/original](notebooks/original).

## Dashboard

![Dashboard](docs/dashboard.png)

Choose a category and how cautious the range should be, then download the plan as CSV. A second tab shows how the forecast did in 2013.

## Run it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and `make`. uv installs Python if needed. The data is in the repository.

```sh
git clone https://github.com/abigiyaayele/Walmart-sales-prediction.git
cd Walmart-sales-prediction
make setup
make pipeline    # under a minute: rebuilds the model and everything in reports/
make dashboard   # http://localhost:8501
```

Or with Docker:

```sh
docker build -t walmart-forecast .
docker run --rm -p 8501:8501 walmart-forecast
```

Forecast from the saved model:

```sh
uv run walmart-forecast forecast --months 1
```

```csv
month,category,forecast,low,high
2014-01,WomenClothing,2483.1,2288.7,2693.9
2014-01,MenClothing,641.1,590.9,695.5
2014-01,OtherClothing,1108.8,1022.0,1203.0
```

`make test` runs the tests and `make lint` checks style and types. `uv run pre-commit install` runs the same checks before each commit. Settings such as the test year and the range are in [configs/default.toml](configs/default.toml).

## Data

[Walmart Sales Prediction, Pune, March 2023](https://www.kaggle.com/competitions/walmart-sales-prediction-pune-march-2023) on Kaggle.

| File | Content |
| --- | --- |
| `train.csv` | Monthly sales by category, 2009 to 2013, in thousand dollars |
| `macro_economic.xlsx` | GDP, prices, unemployment, wages and cotton price by month |
| `WeatherData.xlsx` | Daily weather for one unnamed place |
| `Events_HolidaysData.xlsx` | Holidays and events, 2009 to 2016 |

`reports/kaggle_submission.csv` has the 2014 forecast in the competition's format. It has not been submitted, so there is no Kaggle score to report.

## Project structure

```
app/dashboard.py          Streamlit dashboard
configs/default.toml      dates and settings
data/raw/                 the competition files, unchanged
data/external/            US Census sales, used only for the checks above
notebooks/original/       the first version, kept as a record
reports/                  findings, forecasts and figures, written by the pipeline
src/walmart_forecast/
  data.py                 loading, repairs and checks
  features.py             calendar, Easter and lag features
  models.py               the models, behind one interface
  evaluation.py           rolling backtests and scores
  intervals.py            forecast ranges
  analysis.py             seasonality, growth and driver tests
  source_check.py         comparison with the Census, and the 2014 test
  pipeline.py             the full run, saving and loading the model
  report.py, plots.py     findings and figures
tests/                    unit, leakage, end-to-end and dashboard tests
```

## Choices

| Tool | Why |
| --- | --- |
| statsmodels | Holt-Winters and SARIMA suit short monthly series |
| scikit-learn | Ridge regression and boosted trees, to test whether machine learning adds anything |
| Streamlit | Planners can use the forecast without code |
| uv, ruff, mypy, pytest, GitHub Actions | A locked install, and the same checks on every pull request |

There is no deep learning, because 60 months are too few. There is no prediction API or experiment server either: the forecast changes at most once a month, and a CSV and a dashboard cover its users.

## Limitations

- **Totals only.** The data has no stores, products, prices or promotions, so it cannot guide a single store's orders.
- **Few years.** One test year and five years of history cannot settle which of the top models is best.
- **One growth rate for every category.** If one category breaks from its past, the forecast will lag.
- **Not Walmart's own sales.** Two categories match national Census figures, and the origin of the third is unknown.

**Next step:** rebuild on the full Census series, which has a longer history. That would give more clean test years and a women's category with a known source.

## Author

Abigiya Ayele
