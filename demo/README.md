# Interactive demo: source code

**Live demo:** <https://ragwort15.github.io/cmpe257-early-reading-prediction/reports/Demo.html>

This folder is the source of the interactive demo shown at the presentation. It is plain HTML, CSS and JavaScript with no libraries and no build tools. Running `build.py` combines these files into the single-file version, [`reports/Demo.html`](../reports/Demo.html), which is byte-for-byte the file presented on 20 Nov 2026.

## Files

| File | What it contains |
|---|---|
| `index.html` | Page structure: the top band, the five views and their panels |
| `css/base.css` | Base page reset |
| `css/style.css` | Layout, colours and chart styles |
| `js/app.js` | All behaviour: tab switching, SVG charts, the model and tuning explorers, and the "Predict a student" screener |
| `js/data.js` | The data the page shows, exported from the team's notebooks and result files (see below) |
| `build.py` | Inlines the CSS and JavaScript into `index.html` and writes `reports/Demo.html` |

## Running it

Open `index.html` in any modern browser: double-click it, or run `open demo/index.html` (macOS), `xdg-open demo/index.html` (Linux) or `start demo\index.html` (Windows). Nothing needs to be installed and no server is needed. Only the web fonts come from Google Fonts; without a connection the page uses system fonts.

After editing any file here, rebuild the single-file version:

```bash
python demo/build.py           # writes reports/Demo.html
python demo/build.py --check   # confirms reports/Demo.html matches the source
```

## Data in `js/data.js`

Each constant holds numbers taken from the notebooks and from the CSV and JSON files in `results/`:

| Constant | Contents |
|---|---|
| `P` | The 16 paper features, their summary statistics (mean, scale, min, max, median, 10th and 90th percentiles) and fitted model parameters for both targets |
| `T` | Decision-tree results at each depth (1–20 and unlimited) for both targets, for the overfitting explorer |
| `S` | Labels, model agreement and the 2-D t-SNE embedding of the 706 students |
| `CV` | Feature correlation and covariance matrices |
| `SVMIN`, `SVMPK`, `SVMM` | SVM grid-search scores, the settings chosen in each fold, and the fitted SVMs (scaler, support vectors, coefficients) used for live predictions by `svmDec` |
| `MX` | Each model's cross-validated predictions and fold assignments for the 706 students |
| `SCRM` | Fitted models for both targets used by the "Predict a student" screener |
| `REAL` | The 706 complete students (16 features and two labels) |
| `TL` | Tuning grids and their scores for Random Forest, XGBoost, SVM, Logistic Regression and kNN |
| `D` | Result tables: baselines, the paper's Table 1 comparison, robustness, MaskMLP pretraining and collapse, loss ablation, feature importance and tuning |

The page does no training. Every prediction it shows comes from these saved values.
