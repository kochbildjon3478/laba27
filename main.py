import json
import os
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

THRESHOLD = 0.15

# Шаг 1. Загружаем документы и строим векторный индекс.
with open("knowledge.json", encoding="utf-8") as file:
    docs = json.load(file)

vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
index = vec.fit_transform([doc["text"] for doc in docs])
print("=== Шаг 1. Документы и индекс ===")
print("Документов:", len(docs), "форма индекса:", index.shape)

# Шаг 2. Ищем похожие документы и возвращаем ответ с источником.
def retrieve(question, k=2):
    scores = cosine_similarity(vec.transform([question]), index)[0]
    order = scores.argsort()[::-1][:k]
    return [(docs[i], float(scores[i])) for i in order]


def answer(question, threshold=THRESHOLD):
    hits = retrieve(question)
    if not hits or hits[0][1] < threshold:
        return "Нет данных в базе знаний"
    doc, score = hits[0]
    return f"[{doc['id']}] {doc['text']} (score={score:.2f})"


print("\n=== Шаг 2. Поиск ответов ===")
questions = [
    "Как забронировать игровое место?",
    "Как вернуть билет?",
    "квазипиксель"
]
for question in questions:
    print(question, "->", answer(question))

# Шаг 3. Собираем контекст для языковой модели.
def make_prompt(question, threshold=THRESHOLD):
    hits = retrieve(question)
    if not hits or hits[0][1] < threshold:
        return None
    context = "\n".join(
        f"[{doc['id']}] {doc['text']}" for doc, score in hits if score >= threshold
    )
    return (
        "Ответь только по контексту и укажи id источника. "
        "Если ответа нет, так и скажи.\nКонтекст:\n"
        + context + "\nВопрос: " + question
    )


print("\n=== Шаг 3. Контекст для LLM ===")
prompt = make_prompt("Как вернуть билет?")
print("Контекст для LLM:", prompt)
if prompt and os.getenv("REAL_LLM") == "1":
    try:
        response = requests.post(
            "http://127.0.0.1:11434/api/chat",
            json={
                "model": os.getenv("OLLAMA_MODEL", "qwen2.5:0.5b"),
                "messages": [{"role": "user", "content": prompt}],
                "stream": False
            },
            timeout=90
        )
        response.raise_for_status()
        print("LLM:", response.json()["message"]["content"])
    except (requests.RequestException, KeyError, ValueError):
        print("LLM недоступна; используйте извлечённый текст")
else:
    print("Режим без LLM: показан найденный контекст, генерация не выполнялась.")

# Самостоятельное задание 1. Добавляем новый документ K7.
print("\n=== Самостоятельное задание 1. Новый документ ===")
new_doc = next((doc for doc in docs if doc["id"] == "K7"), None)
if new_doc is None:
    new_doc = {"id": "K7", "text": "Для турнира нужна регистрация за 24 часа."}
    docs.append(new_doc)
    with open("knowledge.json", "w", encoding="utf-8") as file:
        json.dump(docs, file, ensure_ascii=False, indent=2)
    # После добавления документа строим индекс заново.
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    index = vec.fit_transform([doc["text"] for doc in docs])
print("Документов после добавления:", len(docs))
print("Когда нужна регистрация для турнира? ->", answer("Когда нужна регистрация для турнира?"))

# Самостоятельное задание 2. Проверяем три известных, один похожий и один посторонний вопрос.
print("\n=== Самостоятельное задание 2. Таблица проверки ===")
checks = [
    ("Как забронировать игровое место?", "K1"),
    ("Как получить обратно деньги за билет?", "K2"),
    ("Во сколько открывается клуб?", "K3"),
    ("Каким образом выбрать компьютер и закрепить бронь?", "K1"),
    ("Как приготовить борщ?", "отказ")
]
print(f"{'Вопрос':55} {'Ожидание':10} {'Результат':12} {'Score':>7}")
for question, expected in checks:
    hits = retrieve(question)
    doc, score = hits[0]
    actual = doc["id"] if score >= THRESHOLD else "отказ"
    print(f"{question:55} {expected:10} {actual:12} {score:7.3f}")

# Самостоятельное задание 3. Сравниваем три порога на одинаковых вопросах.
print("\n=== Самостоятельное задание 3. Сравнение порогов ===")
threshold_questions = [item[0] for item in checks]
for threshold in [0.05, 0.15, 0.40]:
    accepted = 0
    print("Порог:", threshold)
    for question in threshold_questions:
        hits = retrieve(question)
        result = answer(question, threshold)
        if hits and hits[0][1] >= threshold:
            accepted += 1
        print(" ", question, "->", result)
    print("Принятых ответов:", accepted, "из", len(threshold_questions))

# Мини-челлендж. Проверяем пограничный вопрос с частичным совпадением слов.
print("\n=== Мини-челлендж ===")
edge_question = "Можно ли отменить заказ на компьютер?"
edge_hits = retrieve(edge_question)
print("До запуска предположение: вероятно, будет найден K6 из-за слов об отмене брони.")
print("Вопрос:", edge_question)
print("Лучшее совпадение:", edge_hits[0][0]["id"], "score=", round(edge_hits[0][1], 3))
print("Ответ:", answer(edge_question))
print("Совпадение слов не гарантирует, что найденный документ полностью отвечает на вопрос.")

print("\nКонтрольные вопросы:")
print("1. RAG сначала находит документы, а затем передаёт их контекст модели.")
print("2. Источник нужен, чтобы можно было проверить, откуда взят ответ.")
print("3. Низкий score означает слабое совпадение; безопаснее отказаться от ответа.")
