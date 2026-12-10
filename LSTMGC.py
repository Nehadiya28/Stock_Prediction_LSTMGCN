"""Paper-oriented reproduction of Amiri et al. (2025), with explicit notes on underspecified details.

Primary experiment: next-day daily opening-price prediction from historical opening prices,
DTW-derived inter-stock graph, graph convolution, LSTM and temporal multi-head attention.
No external/macro variables or technical indicators are included in the paper-reproduction input.

The paper does not fully specify its DTW-to-similarity scaling, sequence length, or every GCN
implementation detail. This implementation makes those choices explicit in the README/output config.
"""
import argparse, json, os, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import Ridge

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:
    HAVE_NUMBA = False
    def njit(*args, **kwargs):
        return args[0] if args and callable(args[0]) else (lambda f: f)


def section(s): print("\n" + "=" * 76 + f"\n  {s}\n" + "=" * 76)
def status(k, v): print(f"  {k:<27}: {v}")


def load_prices(path, start, end, limit=0):
    px = pd.read_csv(path, index_col=0, parse_dates=True).sort_index().loc[start:end]
    # The supplied file has four fully empty columns (CTRA, HES, PXD, TTFNF).
    dropped_empty = list(px.columns[px.isna().all()])
    px = px.dropna(axis=1, how="all")
    # Paper states forward-fill. Do not back-fill: that would insert future prices into the past.
    px = px.ffill().dropna(axis=0, how="any")
    if limit:
        px = px.iloc[:, :limit]
    if px.empty or px.shape[1] < 2:
        raise ValueError("Not enough complete stock data after forward-fill. Check the CSV/date range.")
    section("DATA")
    status("Stocks available", px.shape[1])
    status("Empty columns removed", ", ".join(dropped_empty) or "none")
    status("Observations", f"{len(px):,} ({px.index[0].date()} to {px.index[-1].date()})")
    return px


@njit(cache=True)
def dtw_distance(a, b, band):
    n, m = len(a), len(b)
    inf = 1e30
    prev = np.full(m + 1, inf); curr = np.full(m + 1, inf)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr[:] = inf
        lo = max(1, i - band); hi = min(m, i + band)
        for j in range(lo, hi + 1):
            curr[j] = abs(a[i-1] - b[j-1]) + min(prev[j], curr[j-1], prev[j-1])
        prev, curr = curr, prev
    return prev[m]


def build_graph(train_prices, threshold=0.7, band=50):
    """DTW distances -> Gaussian similarities; scaling is an explicit reproducibility choice."""
    t0 = time.time()
    # Normalize each stock's training series to [0,1] before pairwise DTW.
    lo, hi = train_prices.min(0), train_prices.max(0)
    p = (train_prices - lo) / np.maximum(hi - lo, 1e-12)
    p = np.ascontiguousarray(p.T.astype(np.float64))
    n = p.shape[0]
    d = np.zeros((n, n), dtype=np.float64)
    step = 1 if HAVE_NUMBA else max(1, len(p[0]) // 500)
    for i in range(n):
        for j in range(i + 1, n):
            d[i,j] = d[j,i] = dtw_distance(p[i,::step], p[j,::step], max(1, band // step))
    upper = d[np.triu_indices(n, 1)]
    sigma = float(np.median(upper[upper > 0])) if np.any(upper > 0) else 1.0
    sim = np.exp(-np.square(d / max(sigma, 1e-12)))
    np.fill_diagonal(sim, 0.0)
    # Paper: retain Cij >= 0.7 and use Gaussian kernel weights on retained edges.
    weighted = np.where(sim >= threshold, sim, 0.0)
    degree = weighted.sum(axis=1, keepdims=True)
    # Weighted neighbour mean; isolated nodes remain with zero neighbour contribution.
    adj = weighted / np.maximum(degree, 1e-12)
    edges = int(np.count_nonzero(np.triu(weighted, 1)))
    section("DTW GRAPH")
    status("Nodes / undirected edges", f"{n} / {edges}")
    status("Similarity threshold", threshold)
    status("Elapsed", f"{time.time()-t0:.1f}s")
    if edges == 0: print("  WARNING: no edges survived; inspect --threshold or DTW scaling.")
    return adj.astype(np.float32), sim


class GraphConv(layers.Layer):
    def __init__(self, adjacency, units=32, **kwargs):
        super().__init__(**kwargs)
        self.adj = tf.constant(adjacency, dtype=tf.float32)
        self.proj = layers.Dense(units, activation="relu")
    def call(self, x):
        # x: batch,time,stocks,features. Preserve self features and aggregate neighbours.
        neigh = tf.einsum("ij,btjf->btif", self.adj, x)
        return self.proj(tf.concat([x, neigh], axis=-1))


class StockSequence(layers.Layer):
    def call(self, x):
        x = tf.transpose(x, [0, 2, 1, 3])
        s = tf.shape(x)
        return tf.reshape(x, [s[0] * s[1], s[2], s[3]])


class RestoreStockAxis(layers.Layer):
    """Restore (batch * stocks, 1) predictions to (batch, stocks)."""
    def __init__(self, n_stocks, **kwargs):
        super().__init__(**kwargs)
        self.n_stocks = int(n_stocks)

    def call(self, x):
        batch_size = tf.shape(x)[0] // self.n_stocks
        return tf.reshape(x, [batch_size, self.n_stocks])

    def compute_output_shape(self, input_shape):
        return (None, self.n_stocks)


class TemporalAttention(layers.Layer):
    """Multi-head self-attention followed by learned temporal attention pooling."""
    def __init__(self, heads=4, att_dim=128, dropout=0.3, **kwargs):
        super().__init__(**kwargs)
        self.mha = layers.MultiHeadAttention(num_heads=heads, key_dim=att_dim // heads, dropout=dropout)
        self.score = layers.Dense(1)
    def call(self, x, training=None):
        h = self.mha(x, x, training=training)
        w = tf.nn.softmax(self.score(h), axis=1)
        return tf.reduce_sum(h * w, axis=1)


# load_external_features downloads 9 series from Yahoo Finance: Brent, WTI, natural gas, 
# gold, the US dollar index, the XLE energy ETF, the S&P 500, the VIX and the US 10-year yield.
def load_external_features(index, start, end, cache_dir="data/external_cache"):
    """Download lagged market/commodity features; this is an extension to the paper."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install yfinance to use --external (pip install yfinance).") from exc
    os.makedirs(cache_dir, exist_ok=True)
    symbols = {"Brent":"BZ=F", "WTI":"CL=F", "NaturalGas":"NG=F", "Gold":"GC=F",
               "USD":"DX-Y.NYB", "XLE":"XLE", "SP500":"^GSPC", "VIX":"^VIX", "US10Y":"^TNX"}
    cols=[]; end_exclusive=(pd.Timestamp(end)+pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for name,symbol in symbols.items():
        cache=os.path.join(cache_dir,f"{name}_{start}_{end}.csv"); ser=None
        if os.path.exists(cache):
            try: ser=pd.read_csv(cache,index_col=0,parse_dates=True).iloc[:,0]
            except Exception: ser=None
        if ser is None or ser.empty:
            raw=yf.download(symbol,start=start,end=end_exclusive,auto_adjust=True,progress=False,threads=False)
            if raw is None or raw.empty: raise RuntimeError(f"No external data returned for {name} ({symbol}).")
            close=raw["Close"]
            if isinstance(close,pd.DataFrame): close=close.iloc[:,0]
            ser=pd.to_numeric(close,errors="coerce").rename(name); ser.to_frame().to_csv(cache)
        cols.append(ser.rename(name))
    levels=pd.concat(cols,axis=1).sort_index(); feat=levels.pct_change()
    feat["US10Y"]=levels["US10Y"].diff()
    feat=feat.replace([np.inf,-np.inf],np.nan).reindex(index).ffill().shift(1).fillna(0.0)
    return feat.astype(np.float32)


def build_input_tensor(prices, dates, window, train_count, use_external):
    nwin=len(prices)-window; train_targets=prices[window:train_count+window]
    p_mean=train_targets.mean(axis=0); p_std=train_targets.std(axis=0); p_std=np.where(p_std<1e-8,1.0,p_std)
    scaled=(prices-p_mean)/p_std
    price_x=np.stack([scaled[i:i+window] for i in range(nwin)],axis=0)[...,None]
    names=["opening_price"]
    if not use_external: return price_x.astype(np.float32),p_mean,p_std,names
    ext=load_external_features(dates,dates[0].strftime("%Y-%m-%d"),dates[-1].strftime("%Y-%m-%d"))
    vals=ext.to_numpy(dtype=np.float32); cut=train_count+window
    mu=vals[:cut].mean(axis=0); sd=vals[:cut].std(axis=0); sd=np.where(sd<1e-6,1.0,sd)
    vals=(vals-mu)/sd
    ew=np.stack([vals[i:i+window] for i in range(nwin)],axis=0)
    ew=np.repeat(ew[:,:,None,:],prices.shape[1],axis=2)
    names += list(ext.columns)
    return np.concatenate([price_x,ew],axis=-1).astype(np.float32),p_mean,p_std,names


def make_model(kind, window, n_stocks, adjacency, feature_dim=1, units=64, heads=4, att_dim=128, dropout=0.3, residual=True):
    inp = keras.Input((window, n_stocks, feature_dim), name="stock_and_external_features")
    adj = adjacency if kind == "LSTMGC" else np.zeros_like(adjacency)
    x = GraphConv(adj, 32, name="graph_convolution")(inp)
    x = StockSequence()(x)
    if kind in ("LSTMGC", "LSTM+Attention"):
        x = layers.LSTM(units, return_sequences=True)(x)
        x = TemporalAttention(heads, att_dim, dropout)(x)
    elif kind == "LSTM":
        x = layers.LSTM(units)(x)
    elif kind == "GRU":
        x = layers.GRU(units)(x)
    elif kind == "MLP":
        x = layers.Flatten()(x)
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dense(units // 2, activation="relu")(x)

    x = layers.Dropout(dropout)(x)
    x = layers.Dense(1)(x)
    delta = RestoreStockAxis(n_stocks, name="restore_stock_axis")(x)
    if residual:
        last = layers.Lambda(lambda t: t[:, -1, :, 0], name="last_price")(inp)
        out = layers.Add()([last, delta])
    else:
        out = delta
    return keras.Model(inp, out, name=kind.replace("+", "_"))


class WindowSequence(keras.utils.Sequence):
    def __init__(self, x, y, indices, batch_size=64, shuffle=False):
        self.x, self.y = x, y
        self.indices = np.asarray(indices, dtype=np.int64)
        self.batch_size, self.shuffle = batch_size, shuffle
        self.order = self.indices.copy()
        self.on_epoch_end()
    def __len__(self): return int(np.ceil(len(self.order) / self.batch_size))
    def __getitem__(self, i):
        ids = self.order[i*self.batch_size:(i+1)*self.batch_size]
        return self.x[ids], self.y[ids]
    def on_epoch_end(self):
        if self.shuffle: np.random.shuffle(self.order)


def metrics(y, p, price_scale, price_mean):
    # y and p are standardized opening-price targets; report metrics in actual currency units.
    yt = y * price_scale + price_mean
    yp = p * price_scale + price_mean
    err = yt - yp
    mse = np.mean(err**2, axis=0)
    mae = np.mean(np.abs(err), axis=0)
    rmse = np.sqrt(mse)
    denom = np.sum((yt - yt.mean(axis=0))**2, axis=0)
    r2 = 1 - np.sum(err**2, axis=0) / np.maximum(denom, 1e-12)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default="data/open_prices.csv")
    ap.add_argument("--start", default="2011-03-01")
    ap.add_argument("--end", default="2024-09-26")
    ap.add_argument("--window", type=int, default=129, help="129 observations reproduces the paper's reported 3,288 samples from 3,417 dates.")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.0002)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--dtw-band", type=int, default=50)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Debug only; omit for the full available stock set.")
    ap.add_argument("--external", action="store_true", help="Add lagged commodity and macro factors (extension to paper).")
    ap.add_argument("--focus", default="XOM,CVX,PCCYF")
    ap.add_argument("--out", default="paper_results")
    ap.add_argument("--residual", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    px = load_prices(args.csv, args.start, args.end, args.limit)
    tickers = list(px.columns); prices = px.to_numpy(dtype=np.float32)
    n_days, n_stocks = prices.shape
    L = args.window
    if n_days <= L + 20: raise ValueError("Not enough observations for the selected window.")

    # Chronological windows. Each input uses L consecutive opens; target is the following day's open.
    n_windows = n_days - L
    n_train = int(0.70 * n_windows)
    n_val = int(0.20 * n_windows)
    train_idx = np.arange(0, n_train)
    val_idx = np.arange(n_train, n_train + n_val)
    test_idx = np.arange(n_train + n_val, n_windows)
    X, p_mean, p_std, input_channels = build_input_tensor(prices, px.index, L, n_train, args.external)
    Y = ((prices[L:] - p_mean) / p_std).astype(np.float32)
    status("Target", "next-day opening price (paper target)")
    status("Input features", ", ".join(input_channels))
    status("External factors", "ON (lagged one trading session)" if args.external else "OFF (paper baseline)")
    status("Window train/val/test", f"{len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    status("Test dates", f"{px.index[L+test_idx[0]].date()} to {px.index[L+test_idx[-1]].date()}")

    # Graph is estimated only from the training-period historical opening prices.
    train_days_for_graph = n_train + L
    adjacency, similarity = build_graph(prices[:train_days_for_graph], args.threshold, args.dtw_band)
    train = WindowSequence(X, Y, train_idx, args.batch, True)
    val = WindowSequence(X, Y, val_idx, args.batch, False)
    test = WindowSequence(X, Y, test_idx, args.batch, False)
    y_test = Y[test_idx]

    model_names = ["LSTMGC", "LSTM+Attention", "LSTM", "GRU", "MLP"]
    results, predictions = {}, {}
    section("TRAINING")
    for kind in model_names:
        run_metrics, run_preds = [], []
        for run in range(args.runs):
            seed = args.seed + run
            keras.utils.set_random_seed(seed)
            model = make_model(kind, L, n_stocks, adjacency, feature_dim=X.shape[-1], residual=args.residual)
            model.compile(optimizer=keras.optimizers.RMSprop(learning_rate=args.lr), loss="mse")
            early = keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience,
                                                  restore_best_weights=True)
            t0 = time.time()
            hist = model.fit(train, validation_data=val, epochs=args.epochs, callbacks=[early], verbose=0)
            pred = model.predict(test, verbose=0)
            run_preds.append(pred)
            run_metrics.append(metrics(y_test, pred, p_std, p_mean))
            print(f"  {kind:<16} run {run+1}/{args.runs}, epochs={len(hist.history['loss'])}, "
                  f"best val MSE={min(hist.history['val_loss']):.5f}, {time.time()-t0:.1f}s")
        predictions[kind] = np.mean(run_preds, axis=0)
        results[kind] = run_metrics

    # Linear-regression comparator on the same opening-price windows.
    flat_x = X[train_idx].reshape(len(train_idx), -1)
    flat_test = X[test_idx].reshape(len(test_idx), -1)
    ridge = Ridge(alpha=1.0).fit(flat_x, Y[train_idx])
    predictions["Linear Regression"] = ridge.predict(flat_test)
    results["Linear Regression"] = [metrics(y_test, predictions["Linear Regression"], p_std, p_mean)]

    predictions["Naive"] = X[test_idx, -1, :, 0]
    results["Naive"] = [metrics(y_test, predictions["Naive"], p_std, p_mean)]

    rows = []
    for name, runs in results.items():
        cols = {m: np.mean([np.mean(r[m]) for r in runs]) for m in ("MSE", "RMSE", "MAE", "R2")}
        rows.append((name, cols))
    summary = pd.DataFrame({name: vals for name, vals in rows}).T
    summary = summary.sort_values("RMSE")
    section("TEST RESULTS — PAPER METRICS")
    print(summary.to_string(float_format=lambda x: f"{x:.6g}"))
    summary.to_csv(os.path.join(args.out, "summary.csv"))

    # Per-stock metric table, predictions and configuration.
    per_stock = []
    for model_name, pred in predictions.items():
        m = metrics(y_test, pred, p_std, p_mean)
        for j, ticker in enumerate(tickers):
            per_stock.append({"ticker": ticker, "model": model_name,
                              "MSE": m["MSE"][j], "RMSE": m["RMSE"][j],
                              "MAE": m["MAE"][j], "R2": m["R2"][j]})
    pd.DataFrame(per_stock).to_csv(os.path.join(args.out, "per_stock_metrics.csv"), index=False)
    pred_rows = []
    test_dates = px.index[L + test_idx]
    actual_prices = y_test * p_std + p_mean
    for model_name, pred in predictions.items():
        pred_prices = pred * p_std + p_mean
        for i, date in enumerate(test_dates):
            for j, ticker in enumerate(tickers):
                pred_rows.append((date, ticker, model_name, actual_prices[i,j], pred_prices[i,j]))
    pd.DataFrame(pred_rows, columns=["date", "ticker", "model", "actual_open", "predicted_open"]).to_csv(
        os.path.join(args.out, "predictions.csv"), index=False)

    plt.figure(figsize=(10, 8)); plt.imshow(similarity, aspect="auto"); plt.colorbar(label="DTW Gaussian similarity")
    plt.xticks(range(n_stocks), tickers, rotation=90, fontsize=6); plt.yticks(range(n_stocks), tickers, fontsize=6)
    plt.title("DTW-derived inter-stock similarity"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "dtw_similarity.png"), dpi=150); plt.close()
    plt.figure(figsize=(9, 5)); summary["RMSE"].sort_values().plot(kind="barh")
    plt.xlabel("Test RMSE (opening-price units; lower is better)"); plt.tight_layout()
    plt.savefig(os.path.join(args.out, "rmse_comparison.png"), dpi=150); plt.close()

    focus = [t for t in args.focus.split(",") if t in tickers]
    for ticker in focus:
        j = tickers.index(ticker)
        plt.figure(figsize=(11, 4)); plt.plot(test_dates, actual_prices[:,j], label="Actual", color="black", linewidth=1.5)
        for model_name in ("LSTMGC", "LSTM+Attention", "LSTM", "Naive"):
            if model_name in predictions:
                plt.plot(test_dates, predictions[model_name][:, j]*p_std[j]+p_mean[j], label=model_name, alpha=.8)
                
            elif model_name in predictions:
                plt.plot(test_dates, predictions[model_name][:,j]*p_std[j]+p_mean[j], label=model_name, alpha=.8)
        plt.title(f"{ticker}: next-day opening-price prediction"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(args.out, f"forecast_{ticker}.png"), dpi=140); plt.close()

    config = {"paper": "Amiri et al. (2025)", "target": "next-day opening price", "input": "historical opening prices plus lagged external factors" if args.external else "historical opening price only",
              "external_factors_enabled": bool(args.external), "external_features": input_channels[1:],
              "stocks_used": tickers, "n_stocks": n_stocks, "n_days": n_days, "window": L,
              "split_windows": {"train": len(train_idx), "validation": len(val_idx), "test": len(test_idx)},
              "optimizer": "RMSprop", "learning_rate": args.lr, "loss": "MSE", "epochs_max": args.epochs,
              "early_stopping_patience": args.patience, "batch_size": args.batch,
              "lstm_units": 64, "attention_heads": 4, "attention_dropout": 0.3,
              "attention_dimension": 128, "graph_threshold": args.threshold,
              "dtw_similarity_mapping": "exp(-(DTW_distance / median_positive_pairwise_DTW_distance)^2); explicit implementation choice",
              "notes": ["Paper reports 50 stocks; supplied CSV contains 46 populated columns and 4 entirely empty columns.",
                        "Paper does not specify sequence length or exact DTW distance-to-correlation scaling.",
                        ("External factors are an extension, not part of the original paper input." if args.external else "No external factors enabled; paper-oriented baseline.")]}
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f: json.dump(config, f, indent=2)
    print(f"\nSaved results to: {args.out}")

if __name__ == "__main__":
    main()
