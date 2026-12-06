from datetime import datetime
from pathlib import Path

import numpy as np

from load_data import load_data

BASE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BASE_DIR / "results"


def get_revenue(row):
    return float(row["Unit price"]) * int(row["Quantity"])


def get_month(row):
    date = datetime.strptime(row["Date"], "%m/%d/%Y")
    return date.strftime("%Y-%m")


def sum_values(values):
    total = 0
    for value in values:
        total += value
    return total


def average(values):
    if len(values) == 0:
        return 0
    return sum_values(values) / len(values)


def group_sum(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if key not in result:
            result[key] = 0
        result[key] += get_revenue(row)
    return result


def group_count(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if key not in result:
            result[key] = 0
        result[key] += 1
    return result


def main():
    rows = load_data()
    if len(rows) == 0:
        print("В CSV нет строк с данными.")
        return

    revenues = [get_revenue(row) for row in rows]
    category_totals = group_sum(rows, "Product line")
    city_totals = group_sum(rows, "City")

    monthly_totals = {}
    for row in rows:
        month = get_month(row)
        if month not in monthly_totals:
            monthly_totals[month] = 0
        monthly_totals[month] += get_revenue(row)

    best_category = max(category_totals, key=category_totals.get)
    best_city = max(city_totals, key=city_totals.get)
    worst_city = min(city_totals, key=city_totals.get)
    average_check = average(revenues)

    city_names = sorted(city_totals, key=lambda city: city_totals[city], reverse=True)
    if len(city_names) >= 2:
        city_parts = [f"{city} — {city_totals[city]:.2f}" for city in city_names]
        city_comparison = "Сравнение городов: " + "; ".join(city_parts) + "."
    else:
        city_comparison = "Для сравнения недостаточно городов."

    values = np.array([float(row["Unit price"]) for row in rows])
    above_average = values[values > values.mean()]

    table = np.array([[float(row["Unit price"]), int(row["Quantity"])] for row in rows])

    answers = [
        f"Строк в файле: {len(rows)}",
        f"Общая выручка без налога: {sum_values(revenues):.2f}",
        f"Категория с самой большой выручкой: {best_category} ({category_totals[best_category]:.2f})",
        f"Месяц с самой большой выручкой: {max(monthly_totals, key=monthly_totals.get)} ({max(monthly_totals.values()):.2f})",
        f"Город с самой большой выручкой: {best_city} ({city_totals[best_city]:.2f})",
        f"Город с самой маленькой выручкой: {worst_city} ({city_totals[worst_city]:.2f})",
        city_comparison,
        f"Средняя выручка с одной покупки: {average_check:.2f}",
        "",
        "NumPy:",
        f"Форма массива цен: {values.shape}",
        f"Средняя цена: {values.mean():.2f}",
        f"Максимальная цена: {values.max():.2f}",
        f"Количество цен выше среднего: {len(above_average)}",
        f"Форма таблицы (цена, количество): {table.shape}",
        f"Первые три строки таблицы: {table[:3, :2].tolist()}"
    ]

    RESULTS_DIR.mkdir(exist_ok=True)
    output_file = RESULTS_DIR / "answers.txt"
    with open(output_file, "w", encoding="utf-8") as file:
        file.write("\n".join(answers))

    for line in answers:
        print(line)
    print(f"\nРезультаты записаны в файл: {output_file}")


if __name__ == "__main__":
    main()
