# RAG на русскоязычных статьях из Wikipedia

Изначально база данных была создана как часть проекта по курсу "Контролируемая генерация текста", 
целью которого было предсказание ближайшего гиперонима для данного слова (например, 'оливье' → 'салат') для автоматического пополнения таксономии RuWordNet. 
Однако созданная база данных может использоваться и для других задач, где может быть полезно передавать в контекст LLM отрывки из русскоязычных статей из Wikipedia.
Данные для базы данных я взяла [из открытого датасета на Hugging Face](https://huggingface.co/datasets/wikimedia/wikipedia).

## 1. Запуск базы данных

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r wiki_rag/requirements.txt
docker compose -f wiki_rag/compose.yaml up -d
```

## 2. Структура базы данных

| Коллекция | ID точки | Payload | Векторы |
|---|---|---|---|
| `wiki_articles` | Числовой ID статьи | `source_id`, `title`, `url`, `title_normalized`, `title_base_normalized` | Нет |
| `wiki_chunks` | Последовательный ID чанка | `article_id`, `text`, `chunk_index`, `is_lead` | `dense`: `intfloat/multilingual-e5-small`; `sparse`: `Qdrant/bm25` |

Связь: `wiki_chunks.article_id = wiki_articles.id`. Метаданные статьи хранятся
один раз, а поиск выполняется по небольшим фрагментам статьи с собственными векторами.

| Поле | Индекс | Назначение |
|---|---|---|
| `wiki_articles.title_normalized` | KEYWORD | Точное нормализованное название |
| `wiki_articles.title_base_normalized` | KEYWORD | Нормализованное название без завершающего уточнения в скобках |
| `wiki_chunks.article_id` | INTEGER | Фильтрация по фрагментам одной статьи |
| `wiki_chunks.chunk_index` | INTEGER | Отбор по позиции фрагмента статьи |
| `wiki_chunks.is_lead` | BOOL | Вводный фрагмент статьи |

## 3. CRUD

```python
from wiki_rag.store import WikiRAG
from qdrant_client import models

db = WikiRAG()
db.setup()
demo_id = 1
```

### Create

```python
db.put_article(
    demo_id,
    "Оливье (салат)",
    "https://ru.wikipedia.org/wiki/Оливье_(салат)",
    "Оливье́ — закусочный салат русской кухни из отварных корнеплодов, солёных огурцов, яиц с мясом или варёной колбасой в майонезной заправке."
)
```

### Read

```python
print(db.get_article(demo_id))
for chunk in db.get_chunks(demo_id):
    print(chunk)
```

### Update

Изменение только URL статьи не пересчитывает эмбеддинги:

```python
db.update_metadata(demo_id, "https://ru.wikipedia.org/wiki/Оливье")
print(db.get_article(demo_id)["url"])
```

Изменение названия или текста статьи пересчитывает эмбеддинги:

```python
db.put_article(
    demo_id,
    "Оливье",
    "https://ru.wikipedia.org/wiki/Оливье",
    "Оливье́ — закусочный салат русской кухни из отварных корнеплодов, солёных огурцов, яиц с мясом или варёной колбасой в майонезной заправке.",
    mode="update"
)
print(db.get_chunks(demo_id))
```

### Delete

```python
db.delete_article(demo_id)
try:
    db.get_article(demo_id)
except KeyError as error:
    print(error)

print(db.client.count(
    db.chunks,
    count_filter=models.Filter(must=[models.FieldCondition(key="article_id", match=models.MatchValue(value=demo_id))]),
    exact=True
).count)
```

## 4. Доступные запросы

| Запрос                                                    | Пример запроса на Python |
|-----------------------------------------------------------|---|
| Статья по ID                                              | `db.get_article(demo_id)` |
| Фрагменты статьи по ID                                    | `db.get_chunks(demo_id)` |
| Статья по точному нормализованному названию               | `db.client.scroll(db.articles, scroll_filter=models.Filter(must=[models.FieldCondition(key="title_normalized", match=models.MatchValue(value="оливье"))]))` |
| Вводный фрагмент конкретной статьи                        | `db.client.scroll(db.chunks, scroll_filter=models.Filter(must=[models.FieldCondition(key="article_id", match=models.MatchValue(value=demo_id)), models.FieldCondition(key="is_lead", match=models.MatchValue(value=True))]))` |
| Подсчёт статей без служебного счётчика                    | `db.client.count(db.articles, count_filter=models.Filter(must_not=[models.HasIdCondition(has_id=[2 ** 64 - 1])]), exact=True).count` |
| Подсчёт чанков                                            | `db.client.count(db.chunks, exact=True).count` |
| Семантический поиск                                       | `db.retrieve(word, mode="dense")` |
| Гибридный поиск                                           | `db.retrieve(word, mode="hybrid")` |
