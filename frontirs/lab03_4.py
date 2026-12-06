
import json
import os
import time
import zipfile
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("LLM_API_KEY")
base_url = os.getenv("LLM_BASE_URL")
model_name = os.getenv("LLM_MODEL")

if not api_key or not base_url or not model_name:
    raise ValueError("Проверьте значения в файле .env")

client = OpenAI(
    api_key=api_key,
    base_url=base_url,
)

# Ответы на вопросы:
# 1. .env хранит настройки и секреты отдельно от исходного кода.
# 2. LLM_BASE_URL — адрес API-сервера, LLM_MODEL — имя модели.
# 3. API-ключ секретный: его нельзя передавать другим людям
#    или прикладывать к сдаче, чтобы им не воспользовались.

response = client.responses.create(
    model=model_name,
    instructions="Отвечай по-русски ровно одним коротким предложением.",
    input="Что такое словарь в Python?",
)

answer = response.output_text
print("Ответ на первый вопрос:", answer)

(OUTPUT_DIR / "first_answer.txt").write_text(
    answer,
    encoding="utf-8",
)

# Ответы на вопросы:
# 1. instructions задаёт правила и стиль ответа модели.
# 2. input передаёт вопрос или основное сообщение модели.
# 3. Запрос отправляет метод client.responses.create().
# 4. Готовый текст находится в поле response.output_text.

questions = [
    "Что такое ключ словаря?",
    "Что такое значение словаря?",
    "Как получить значение по ключу?",
]

times = []
timing_data = []
token_response = None

for index, question in enumerate(questions):
    started_at = time.perf_counter()

    measured_response = client.responses.create(
        model=model_name,
        instructions="Отвечай кратко по-русски.",
        input=question,
    )

    elapsed_seconds = time.perf_counter() - started_at
    times.append(elapsed_seconds)

    timing_data.append({
        "question": question,
        "time_seconds": elapsed_seconds,
    })

    print(f"\nВопрос: {question}")
    print(f"Время: {elapsed_seconds:.4f} секунд")
    print(f"Ответ: {measured_response.output_text}")

    if index == 0:
        token_response = measured_response

average_seconds = sum(times) / len(times)

timing_report = {
    "measurements": timing_data,
    "average_seconds": average_seconds,
}

(OUTPUT_DIR / "timing_report.json").write_text(
    json.dumps(timing_report, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\nСреднее время:", round(average_seconds, 4), "секунд")

print("\nID ответа:", token_response.id)
print("Статус:", token_response.status)
print("Текст:", token_response.output_text)

if token_response.usage is None:
    print("Сервер не вернул сведения о токенах")
else:
    print("Входные токены:", token_response.usage.input_tokens)
    print("Выходные токены:", token_response.usage.output_tokens)
    print("Всего токенов:", token_response.usage.total_tokens)

# Ответы на вопросы:
# 1. perf_counter() измеряет время от начала вызова API
#    до получения ответа.
# 2. Три времени записаны в timing_report.json.
#    Среднее вычислено как сумма времён, делённая на 3.
# 3. Токены находятся в response.usage:
#    input_tokens, output_tokens и total_tokens.
# 4. status показывает состояние выполнения ответа.
# 5. Трёх запусков мало для надёжного вывода:
#    на время влияют сеть, нагрузка и случайные колебания.

class MovieTicket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    movie: Literal["space", "ocean", "forest"] | None
    ticket_count: int | None = Field(ge=1, le=6)
    session: Literal["morning", "day", "evening"] | None
    format: Literal["2d", "3d"] | None

    is_ready: bool
    clarification_question: str | None


messages = [
    "Два билета на фильм space на вечерний сеанс в 3D",
    "Один билет на ocean на утренний сеанс в 2D",
    "Хочу билет на фильм forest",
]

entities_data = []

for message in messages:
    structured_response = client.responses.parse(
        model=model_name,
        instructions=(
            "Извлеки данные билета на фильм из сообщения. "
            "Не добавляй поля вне схемы и не угадывай недостающие "
            "сведения. Если данных недостаточно, is_ready должен "
            "быть False, а clarification_question должен содержать "
            "один уточняющий вопрос. Если данных достаточно, "
            "is_ready должен быть True, а clarification_question "
            "должен быть None. Не считай неизвестные данные известными."
        ),
        input=message,
        text_format=MovieTicket,
    )

    result = structured_response.output_parsed

    if result is None:
        print("Структурированный объект не получен.")
        print("Статус:", structured_response.status)
        print("ID ответа:", structured_response.id)

        print("Содержимое ответа:")
        for item in structured_response.output:
            print(item)

    raise RuntimeError("Не удалось разобрать ответ по модели MovieTicket")

    print("\nРаспознанный билет:")
    print(result)

    entities_data.append(result.model_dump(mode="json"))

(OUTPUT_DIR / "entities_data.json").write_text(
    json.dumps(entities_data, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

# Ответы на вопросы:
# 1. movie, ticket_count, session и format описывают билет.
#    Literal ограничивает допустимые варианты, Field задаёт
#    диапазон количества билетов от 1 до 6.
#    None допускает отсутствие неизвестных данных.
# 2. is_ready=True означает, что данных достаточно;
#    False означает, что требуется уточнение.
# 3. extra="forbid" запрещает модели добавлять поля,
#    которых нет в нашей схеме.
# 4. text_format=MovieTicket задаёт Pydantic-модель
#    для структуры ответа.
# 5. output_parsed содержит объект по заданной схеме,
#    а output_text содержит обычный текст ответа.

first = client.responses.create(
    model=model_name,
    instructions="Отвечай кратко на русском языке.",
    input="Что такое ключ словаря?",
)

second = client.responses.create(
    model=model_name,
    instructions="Отвечай кратко на русском языке.",
    previous_response_id=first.id,
    input="Покажи один короткий пример словаря.",
)

print("\nПервый ответ:", first.output_text)
print("Второй ответ:", second.output_text)

(OUTPUT_DIR / "dialogue_answer.txt").write_text(
    second.output_text,
    encoding="utf-8",
)

# Ответы на вопросы:
# 1. previous_response_id связывает второй запрос с первым
#    и позволяет модели продолжить диалог с его контекстом.
# 2. instructions указываются снова, чтобы задать правила
#    ответа для текущего запроса.
# 3. Второй запрос тоже обрабатывается моделью и расходует
#    токены на новый ввод и генерацию ответа.

zip_path = BASE_DIR / "output.zip"

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
    for file_path in OUTPUT_DIR.iterdir():
        if file_path.is_file():
            archive.write(file_path, arcname=file_path.name)

print("\nГотово! Результаты сохранены в папке output.")
print("Архив создан:", zip_path.name)
