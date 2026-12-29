import json

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data import RESULT_DIR, TARGET, clean, load, load_raw

BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#666666", "#191919"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb", "axes.titlesize": 10, "font.size": 10,
    "xtick.color": GRAY, "ytick.color": GRAY, "axes.labelcolor": GRAY,
})


def check_data():
    raw = load_raw()
    df = clean(raw)
    return {
        "raw_rows": len(raw), "raw_columns": raw.shape[1],
        "missing_in_raw": int(raw.isna().sum().sum()),
        "duplicates_without_id": int(raw.drop(columns="ID").duplicated().sum()),
        "clean_rows": len(df),
        "undocumented_education": int(df.EDUCATION.isna().sum()),
        "undocumented_marriage": int(df.MARRIAGE.isna().sum()),
        "default_count": int(df[TARGET].sum()),
        "default_pct": round(100 * df[TARGET].mean(), 2),
    }


def rate_bars(ax, df, key, title):
    g = df[TARGET].groupby(key, observed=True).agg(["mean", "size"])
    bars = ax.bar([str(k) for k in g.index], 100 * g["mean"], color=BLUE, width=0.65)
    ax.bar_label(bars, fmt="%.0f%%", padding=2, color=INK, fontsize=8,
                 bbox={"fc": "white", "ec": "none", "pad": 0.6}, zorder=5)
    ax.axhline(100 * df[TARGET].mean(), color=GRAY, lw=1, ls="--")
    ax.set_title(title, loc="left")


def plot_rates(df):
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.6))
    delay = df.PAY_1.clip(lower=0, upper=4).map({0: "0", 1: "1", 2: "2", 3: "3", 4: "4+"})
    rate_bars(axes[0, 0], df, delay, "9-р сарын хоцролт (сараар)")
    limit = pd.cut(df.LIMIT_BAL / 1000, [0, 50, 100, 200, 300, 1000],
                   labels=["≤50", "50-100", "100-200", "200-300", ">300"])
    rate_bars(axes[0, 1], df, limit, "Зээлийн лимит (мянган NT$)")
    age = pd.cut(df.AGE, [20, 25, 30, 40, 50, 80],
                 labels=["21-25", "26-30", "31-40", "41-50", "51+"])
    rate_bars(axes[1, 0], df, age, "Нас")
    edu = pd.Categorical(df.EDUCATION.map({1: "Магистр+", 2: "Бакалавр", 3: "Ахлах сург.", 4: "Бусад"}),
                         ["Магистр+", "Бакалавр", "Ахлах сург.", "Бусад"])
    rate_bars(axes[1, 1], df, edu, "Боловсрол")
    for ax in axes.flat:
        ax.margins(y=0.15)
    for ax in axes[:, 0]:
        ax.set_ylabel("Төлбөр зогсоосон, %")
    fig.tight_layout()
    return fig


def plot_counts(df):
    n = df[TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(6.5, 1.7))
    bars = ax.barh(["Төлбөр зогсоосон (1)", "Төлсөн (0)"], [n[1], n[0]],
                   color=[ORANGE, BLUE], height=0.6)
    ax.bar_label(bars, [f"{v:,} ({100 * v / len(df):.1f}%)" for v in (n[1], n[0])],
                 padding=4, color=INK)
    ax.set(xlabel="Харилцагчийн тоо", xlim=(0, 30000))
    return fig


def plot_corr(df):
    num = df.drop(columns=["SEX", "EDUCATION", "MARRIAGE"])
    c = num.corr("spearman")[TARGET].drop(TARGET)
    c = c.reindex(c.abs().sort_values().index[-14:])
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.barh(c.index, c.values, color=[ORANGE if v > 0 else BLUE for v in c], height=0.68)
    ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8, color=INK)
    ax.axvline(0, color="#bbbbbb", lw=1)
    ax.margins(x=0.12)
    ax.set_xlabel("Спирмений корреляц (эерэг = эрсдэл нэмэгдэнэ)")
    return fig


def main():
    RESULT_DIR.mkdir(exist_ok=True)
    q = check_data()
    (RESULT_DIR / "data_quality.json").write_text(json.dumps(q, indent=2), encoding="utf-8")
    print(json.dumps(q, indent=2))
    df = load()
    df.describe().T.round(2).to_csv(RESULT_DIR / "descriptive_statistics.csv")
    plot_counts(df).savefig(RESULT_DIR / "fig1_class_balance.png")
    plot_rates(df).savefig(RESULT_DIR / "fig2_default_rates.png")
    plot_corr(df).savefig(RESULT_DIR / "fig3_correlations.png")


if __name__ == "__main__":
    main()
