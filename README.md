# GCN-LSTM for Energy Stock Price Prediction

Honours course project, Vasavi College of Engineering (Autonomous), Dept. of IT, 2026-27.
Authors: Nehadiya Saman (1602-23-737-027), Vaibhav Shahi (1602-23-737-060)
Guide: Dr. B. Kezia Rani, Associate Professor

Implementation and evaluation of the LSTMGC model of Amiri et al., IEEE Access, vol. 13, 2025
(doi: 10.1109/ACCESS.2025.3536889): a DTW stock-similarity graph, a graph convolution layer,
an LSTM and multi-head attention, predicting the next-day opening price of 46 energy stocks.
We compare it with Linear Regression, MLP, GRU, LSTM, LSTM+Attention (no graph) and a naive
persistence baseline, and add an optional lagged external-factor extension.

## Main finding
No model beats the naive baseline in our setup (window 20, 3 runs, test RMSE in dollars):

| Model | RMSE |
|---|---|
| Naive | 0.6701 |
| LSTM | 0.6713 |
| GRU | 0.6722 |
| MLP | 0.6742 |
| LSTM + Attention | 0.6843 |
| LSTMGC | 0.7014 |
| Linear Regression | 2.2206 |

With lagged external factors, LSTMGC improves from 0.7014 to 0.6778 RMSE but remains behind
Naive (0.6701). We could not reproduce the improvement reported in the paper under our setup.
This is not proof that the method fails: the paper leaves the window length, the DTW-to-similarity
function and the price scaling unspecified (our choices are in the report).

## Setup
Python 3.13, Windows 11, CPU only.

    pip install -r requirements.txt

## Run
    python LSTMGC.py --window 20 --runs 3 --out results_w20
    python LSTMGC.py --window 20 --runs 3 --no-residual --out results_w20_plain
    python LSTMGC.py --window 20 --runs 3 --external --out results_w20_external
    python LSTMGC.py --window 129 --runs 1 --out results_w129

Approximate time per LSTMGC run on a laptop CPU: about 6 minutes at window 20,
about 52 minutes at window 129.

## Folders
- data/ : daily opening prices from Yahoo Finance, 2011-03-01 to 2024-09-26
- results_w20, results_w20_plain, results_w20_external, results_w129 : outputs of each run
  (summary.csv, per_stock_metrics.csv, config.json, figures)

46 of the paper's 50 stocks are used because four columns (CTRA, HES, PXD, TTFNF) are empty.

## Reference
B. Amiri, A. Haddadi and K. F. Mojdehi, "A novel hybrid GCN-LSTM algorithm for energy stock
price prediction," IEEE Access, vol. 13, pp. 24815-24832, 2025.