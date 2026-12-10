from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from load_data import load_data
from analysis import get_revenue, get_month

BASE_DIR = Path(__file__).resolve().parent.parent
CHARTS_DIR = BASE_DIR / "charts"


def main():
    rows = load_data()
    CHARTS_DIR.mkdir(exist_ok=True)

    monthly = defaultdict(float)
    categories = defaultdict(float)
    prices = []
    quantities = []

    for row in rows:
        revenue = get_revenue(row)
        monthly[get_month(row)] += revenue
        categories[row["Product line"]] += revenue
        prices.append(float(row["Unit price"]))
        quantities.append(int(row["Quantity"]))

    months = sorted(monthly)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(months, [monthly[m] for m in months], marker="o")
    ax.set_title("Выручка по месяцам")
    ax.set_xlabel("Месяц")
    ax.set_ylabel("Выручка")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "by_month.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    category_names = list(categories.keys())
    category_values = [categories[name] for name in category_names]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(category_names, category_values)
    ax.set_title("Выручка по категориям товаров")
    ax.set_xlabel("Категория")
    ax.set_ylabel("Выручка")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "by_category.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(prices, bins=15, edgecolor="black")
    ax.set_title("Распределение цен товаров")
    ax.set_xlabel("Цена")
    ax.set_ylabel("Количество записей")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "price_histogram.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(prices, quantities, alpha=0.6)
    ax.set_title("Связь цены и количества товаров")
    ax.set_xlabel("Цена одной единицы")
    ax.set_ylabel("Количество")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "price_quantity_scatter.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("Все четыре графика сохранены в папке charts.")


if __name__ == "__main__":
    main()
