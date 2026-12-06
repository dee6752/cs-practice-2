
import numpy as np
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model_name = os.getenv("EMBEDDING_MODEL")

if not api_key or not base_url or not model_name:
    raise ValueError("Проверь настройки в файле .env")

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
    timeout=120.0,
    max_retries=1
)


def cosine_similarity(a, b):
    return np.dot(a, b) / (
        np.linalg.norm(a) * np.linalg.norm(b)
    )


def compare_vectors(a, b, number_a, number_b):
    cosine = cosine_similarity(a, b)
    cosine_distance = 1 - cosine
    euclidean = np.linalg.norm(a - b)

    print(f"\nВекторы {number_a} и {number_b}:")
    print(f"Косинусное сходство: {cosine:.3f}")
    print(f"Косинусное расстояние: {cosine_distance:.3f}")
    print(f"Евклидово расстояние: {euclidean:.3f}")

    return cosine, euclidean


def get_embeddings(texts):
    response = client.embeddings.create(
        model=model_name,
        input=texts,
        encoding_format="float"
    )

    items = sorted(response.data, key=lambda item: item.index)

    vectors = [
        np.array(item.embedding, dtype=float)
        for item in items
    ]

    return vectors


def print_embeddings(texts, vectors):
    for i, (text, vector) in enumerate(
        zip(texts, vectors), start=1
    ):
        print(f"\nТекст {i}: {text}")
        print(f"Размерность: {len(vector)}")
        print(
            f"Первые три координаты: "
            f"{np.round(vector[:3], 3).tolist()}"
        )
        print(f"Модуль вектора: {np.linalg.norm(vector):.3f}")


def save_vectors(filename, texts, vectors):
    records = []

    for text, vector in zip(texts, vectors):
        records.append({
            "text": text,
            "embedding": vector.tolist()
        })

    output_path = OUTPUT_DIR / filename

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    print(f"\nДанные сохранены в {filename}")


print("\nЗАДАНИЕ 1")

a = np.array([1, 1, 2], dtype=float)
b = np.array([2, 2, 4], dtype=float)
c = np.array([0, 1, 1], dtype=float)

vectors = [a, b, c]
vector_names = ["Вектор 1", "Вектор 2", "Вектор 3"]

for i, vector in enumerate(vectors, start=1):
    print(
        f"{vector_names[i - 1]}: {vector.tolist()}, "
        f"размерность: {len(vector)}, "
        f"модуль: {np.linalg.norm(vector):.3f}"
    )

cos1, euclid1 = compare_vectors(a, b, 1, 2)
cos2, euclid2 = compare_vectors(a, c, 1, 3)
cos3, euclid3 = compare_vectors(b, c, 2, 3)

if cos1 > cos2:
    print("\nПо косинусной мере ближе вектор 2.")
else:
    print("\nПо косинусной мере ближе вектор 3.")

if euclid1 < euclid2:
    print("По евклидову расстоянию ближе вектор 2.")
else:
    print("По евклидову расстоянию ближе вектор 3.")

save_vectors(
    "task1_vectors.json",
    vector_names,
    vectors
)

# ОТВЕТЫ НА ВОПРОСЫ К ЗАДАНИЮ 1
# 1. Размерность каждого вектора равна 3, потому что в каждом из них три числа.
# 2. Модуль показывает длину вектора.
# 3. Косинусное сходство показывает, насколько совпадают направления двух векторов.
# 4. Косинусное расстояние вычисляется как 1 минус косинусное сходство.
# 5. Евклидово расстояние показывает обычное расстояние между двумя векторами.
# 6. По косинусной мере ближе вектор 2, потому что он имеет такое же направление, как вектор 1.
# 7. По евклидову расстоянию ближе вектор 3, так как расстояние между ним и первым вектором меньше.
# 8. Векторы 1 и 2 имеют одинаковое направление, потому что координаты второго вектора в два раза больше.


print("\nЗАДАНИЕ 2")

phrases = [
    "Обед подают до трёх часов",
    "До трёх в столовой можно пообедать",
    "Обед подают после трёх часов"
]

phrase_vectors = get_embeddings(phrases)

print_embeddings(phrases, phrase_vectors)

save_vectors(
    "task2_vectors.json",
    phrases,
    phrase_vectors
)

# ОТВЕТЫ НА ВОПРОСЫ К ЗАДАНИЮ 2
# 1. Все три фразы преобразуются в векторы одинаковой размерности.
# 2. Размерность зависит от выбранной модели эмбеддингов.
# 3. Первые три координаты являются только частью вектора и не показывают весь смысл фразы.
# 4. Модуль показывает длину вектора в многомерном пространстве.


print("\nЗАДАНИЕ 3")

cos_task3_1 = cosine_similarity(
    phrase_vectors[0],
    phrase_vectors[1]
)

cos_task3_2 = cosine_similarity(
    phrase_vectors[0],
    phrase_vectors[2]
)

distance_task3_1 = 1 - cos_task3_1
distance_task3_2 = 1 - cos_task3_2

print("\nПервая и вторая фразы:")
print(f"Косинусное сходство: {cos_task3_1:.3f}")
print(f"Косинусное расстояние: {distance_task3_1:.3f}")

print("\nПервая и третья фразы:")
print(f"Косинусное сходство: {cos_task3_2:.3f}")
print(f"Косинусное расстояние: {distance_task3_2:.3f}")

if cos_task3_1 > cos_task3_2:
    print("\nПервая фраза ближе ко второй.")
else:
    print("\nПервая фраза ближе к третьей.")

# ОТВЕТЫ НА ВОПРОСЫ К ЗАДАНИЮ 3
# 1. Косинусное сходство помогает определить, насколько фразы похожи по смыслу.
# 2. Чем выше косинусное сходство, тем ближе фразы.
# 3. Чем меньше косинусное расстояние, тем больше смысловая близость.
# 4. Первая и вторая фразы должны быть ближе друг к другу, так как обе говорят об обеде до трёх часов.
# 5. Третья фраза отличается от первой тем, что в ней говорится об обеде после трёх часов.
# 6. Эмбеддинги позволяют сравнивать смысл фраз, даже если они написаны разными словами.


print("\nЗАДАНИЕ 4")

query = "Где посмотреть меню столовой на сегодня?"

texts = [
    "Сегодняшнее меню столовой вывешено на стенде у входа и опубликовано на сайте. В нём перечислены блюда, их состав и цены на текущий день. Блюда могут меняться в течение недели. Если у посетителя есть ограничения в питании, состав можно дополнительно уточнить у сотрудника.",

    "Меню программы — список команд на экране компьютера. В нём можно выбрать настройки или открыть файл, но названия сегодняшних блюд столовой там обычно нет. Пункты меню объединяют связанные действия по разделам. Их расположение зависит от приложения и версии интерфейса.",

    "Почтовая служба доставляет письма и посылки. Номер отправления помогает узнать его местонахождение. Информация об отправлении обновляется после обработки в очередном пункте. Получатель может проверять её по номеру."
]

all_texts = [query] + texts
all_vectors = get_embeddings(all_texts)

print_embeddings(all_texts, all_vectors)

query_vector = all_vectors[0]
text_vectors = all_vectors[1:]

similarities = []

for i, vector in enumerate(text_vectors, start=1):
    similarity = cosine_similarity(query_vector, vector)
    similarities.append((i, similarity))

similarities.sort(
    key=lambda item: item[1],
    reverse=True
)

print("\nРезультаты сравнения:")

for number, similarity in similarities:
    print(f"Текст {number}: сходство = {similarity:.3f}")

save_vectors(
    "task4_vectors.json",
    all_texts,
    all_vectors
)

# ОТВЕТЫ НА ВОПРОСЫ К ЗАДАНИЮ 4
# 1. Наиболее подходящим ожидается первый текст, так как он содержит информацию о меню столовой.
# 2. Второй текст связан с меню компьютерной программы, поэтому он хуже подходит к запросу.
# 3. Третий текст посвящён почтовым отправлениям и не связан с запросом.
# 4. Чем выше косинусное сходство, тем лучше текст подходит к запросу.
# 5. Эмбеддинги помогают находить информацию по смыслу, а не только по совпадающим словам.


print("\nДОПОЛНИТЕЛЬНОЕ ЗАДАНИЕ 1")

bonus1_query = "Как узнать, какие блюда сегодня предлагают посетителям в столовой?"

bonus1_vector = get_embeddings([bonus1_query])[0]

bonus1_texts = [bonus1_query] + texts
bonus1_vectors = [bonus1_vector] + text_vectors

bonus1_similarities = []

for i, vector in enumerate(text_vectors, start=1):
    similarity = cosine_similarity(bonus1_vector, vector)
    bonus1_similarities.append((i, similarity))

bonus1_similarities.sort(
    key=lambda item: item[1],
    reverse=True
)

print(f"Новый запрос: {bonus1_query}")
print("\nРезультаты поиска:")

for number, similarity in bonus1_similarities:
    print(f"Текст {number}: сходство = {similarity:.3f}")

save_vectors(
    "bonus1_vectors.json",
    bonus1_texts,
    bonus1_vectors
)

# ОТВЕТЫ НА ВОПРОСЫ К ДОПОЛНИТЕЛЬНОМУ ЗАДАНИЮ 1
# 1. Оценки сходства могут немного измениться, поэтому порядок текстов тоже может поменяться.
# 2. По одному опыту нельзя точно судить об устойчивости поиска. Для этого нужно проверить много разных формулировок запроса.


print("\nДОПОЛНИТЕЛЬНОЕ ЗАДАНИЕ 2")

first_phrase = phrases[0]
extended_phrase = first_phrase + ". Вчера вечером шёл сильный дождь."

bonus2_new_vector = get_embeddings([extended_phrase])[0]

bonus2_texts = [
    first_phrase,
    extended_phrase
]

bonus2_vectors = [
    phrase_vectors[0],
    bonus2_new_vector
]

bonus2_similarity = cosine_similarity(
    bonus2_vectors[0],
    bonus2_vectors[1]
)

print(f"Первая фраза: {first_phrase}")
print(f"Размерность: {len(bonus2_vectors[0])}")

print(f"\nРасширенная фраза: {extended_phrase}")
print(f"Размерность: {len(bonus2_vectors[1])}")

print(f"\nКосинусное сходство: {bonus2_similarity:.3f}")

save_vectors(
    "bonus2_vectors.json",
    bonus2_texts,
    bonus2_vectors
)

# ОТВЕТЫ НА ВОПРОСЫ К ДОПОЛНИТЕЛЬНОМУ ЗАДАНИЮ 2
# 1. Размерность обычно не меняется, потому что для обоих текстов используется одна модель.
# 2. Близость векторов не означает, что тексты одинаковые. Она показывает только сходство их смысла.


print("\nДОПОЛНИТЕЛЬНОЕ ЗАДАНИЕ 3")

bonus3_texts = [
    "Лук нарезали и добавили в салат.",
    "Лучник натянул лук и прицелился в мишень.",
    "овощ",
    "оружие"
]

bonus3_vectors = get_embeddings(bonus3_texts)

print_embeddings(bonus3_texts, bonus3_vectors)

for i in range(2):
    vegetable_similarity = cosine_similarity(
        bonus3_vectors[i],
        bonus3_vectors[2]
    )

    weapon_similarity = cosine_similarity(
        bonus3_vectors[i],
        bonus3_vectors[3]
    )

    print(f"\nФраза: {bonus3_texts[i]}")
    print(f"Сходство со словом 'овощ': {vegetable_similarity:.3f}")
    print(f"Сходство со словом 'оружие': {weapon_similarity:.3f}")

    if vegetable_similarity > weapon_similarity:
        print("Ближайшая подсказка: овощ")
    else:
        print("Ближайшая подсказка: оружие")

save_vectors(
    "bonus3_vectors.json",
    bonus3_texts,
    bonus3_vectors
)

# ОТВЕТЫ НА ВОПРОСЫ К ДОПОЛНИТЕЛЬНОМУ ЗАДАНИЮ 3
# 1. Ближайшая подсказка меняется в зависимости от смысла слова в предложении.
# 2. Модель учитывает остальные слова в предложении и определяет, в каком значении употреблено слово «лук».


