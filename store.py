import json
import pyarrow.parquet as pq
import re
import unicodedata
from collections import Counter
from fastembed import SparseTextEmbedding
from pathlib import Path
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from urllib.parse import urlparse

MODEL = "intfloat/multilingual-e5-small"
BM25_CONFIG = {"model_name": "Qdrant/bm25", "language": "russian"}
CONFIG = {"model": MODEL, "dimension": 384, "chunk_tokens": 256, "overlap_tokens": 32, "sparse": BM25_CONFIG}
COUNTER_ID = 2 ** 64 - 1


def normalize(text):
    text = unicodedata.normalize("NFC", text).replace("\u0301", "")
    return " ".join(text.lower().split())


def required(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name}: требуется непустая строка")
    return value.strip()


def positive(value, name, maximum=1000000):
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= maximum:
        raise ValueError(f"{name}: требуется целое число от 1 до {maximum}")
    return value


def article_id(source_id):
    if isinstance(source_id, str) and re.fullmatch(r"[0-9]+", source_id.strip()):
        source_id = int(source_id.strip())
    if isinstance(source_id, bool) or not isinstance(source_id, int) or source_id < 0:
        raise ValueError(f"article_id: требуется целое число больше 0")
    return source_id


def sparse(text, encoder, is_query=False):
    embeddings = (encoder.query_embed(normalize(text)) if is_query else encoder.embed(normalize(text)))
    embedding = next(iter(embeddings))
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


class WikiRAG:
    def __init__(self, url="http://localhost:6333", device=None):
        self.articles = "wiki_articles"
        self.chunks = "wiki_chunks"
        self.client = QdrantClient(url=url, timeout=120)
        self.encoder = SentenceTransformer(MODEL, device=device)
        self.sparse_encoder = SparseTextEmbedding(**BM25_CONFIG)

    def setup(self):
        if not self.client.collection_exists(self.articles):
            self.client.create_collection(self.articles, vectors_config={})
        if not self.client.collection_exists(self.chunks):
            self.client.create_collection(
                self.chunks,
                vectors_config={"dense": models.VectorParams(size=384, distance=models.Distance.COSINE, on_disk=True)},
                sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
                hnsw_config=models.HnswConfigDiff(on_disk=True)
            )

        for field in ("title_normalized", "title_base_normalized"):
            self.client.create_payload_index(self.articles, field, models.PayloadSchemaType.KEYWORD)

        self.client.create_payload_index(self.chunks, "article_id", models.PayloadSchemaType.INTEGER)
        self.client.create_payload_index(self.chunks, "chunk_index", models.PayloadSchemaType.INTEGER)
        self.client.create_payload_index(self.chunks, "is_lead", models.PayloadSchemaType.BOOL)
        self._counter()

    def _counter(self):
        records = self.client.retrieve(self.articles, ids=[COUNTER_ID])
        if records:
            payload = records[0].payload
            next_chunk_id = payload.get("next_chunk_id")
            if type(next_chunk_id) is not int or not 0 <= next_chunk_id <= COUNTER_ID:
                raise RuntimeError("Повреждён счётчик ID чанков")
            return next_chunk_id

        if self.client.count(self.articles, exact=True).count or self.client.count(self.chunks, exact=True).count:
            raise RuntimeError("Нет счётчика ID чанков для существующих данных")

        counter = models.PointStruct(id=COUNTER_ID, vector={}, payload={"next_chunk_id": 0})
        self.client.upsert(self.articles, points=[counter], wait=True)

        return 0

    def _reserve_chunk_ids(self, count):
        first_id = self._counter()
        self.client.set_payload(self.articles, payload={"next_chunk_id": first_id + count}, points=[COUNTER_ID], wait=True)
        return first_id

    def _filter(self, article_id, **fields):
        return models.Filter(must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))
                                   for key, value in {"article_id": article_id, **fields}.items()])

    def _all(self, collection, scroll_filter):
        offset = None
        while True:
            points, offset = self.client.scroll(collection, scroll_filter=scroll_filter, limit=256, offset=offset, with_vectors=False)
            for point in points:
                yield point
            if offset is None:
                break

    def _split(self, title, text):
        overhead = len(self.encoder.tokenizer.encode("passage: " + title + "\n", add_special_tokens=True))
        budget = min(CONFIG["chunk_tokens"], 512 - overhead - 8)

        chunks = []
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]

        for paragraph in paragraphs:
            start = 0
            tokens = self.encoder.tokenizer.encode(paragraph, add_special_tokens=False)

            while start < len(tokens):
                end = min(start + budget, len(tokens))
                chunk = self.encoder.tokenizer.decode(tokens[start:end], skip_special_tokens=True).strip()
                if chunk:
                    chunks.append(chunk)
                if end == len(tokens):
                    break
                start = end - min(CONFIG["overlap_tokens"], budget // 4)

        return chunks

    def get_article(self, source_id):
        records = self.client.retrieve(self.articles, ids=[article_id(source_id)])
        if not records:
            raise KeyError(f"Статья {source_id} не найдена")
        return records[0].payload

    def get_chunks(self, source_id):
        self.get_article(source_id)
        points = self._all(self.chunks, self._filter(article_id(source_id)))
        return sorted([{"id": point.id, **point.payload} for point in points], key=lambda point: point["chunk_index"])

    def put_article(self, source_id, title, url, text, batch_size=32, mode="insert"):
        source_id = article_id(source_id)
        title, url, text = required(title, "title"), required(url, "url"), required(text, "text")
        if urlparse(url).scheme not in ("http", "https") or not urlparse(url).netloc:
            raise ValueError("url: требуется абсолютный HTTP(S) URL")
        positive(batch_size, "batch_size", 256)
        if mode not in ("insert", "update", "upsert"):
            raise ValueError("mode: insert, update или upsert")

        existing = self.client.retrieve(self.articles, [source_id])
        if existing and mode == "insert":
            raise ValueError(f"Статья {source_id} уже существует")
        if not existing and mode == "update":
            raise KeyError(f"Статья {source_id} не найдена")

        metadata = {"source_id": source_id, "title": title, "url": url,
                    "title_normalized": normalize(title),
                    "title_base_normalized": normalize(re.sub(r"\s*\([^()]*\)\s*$", "", title))}

        self.client.upsert(self.articles, points=[models.PointStruct(id=source_id, vector={}, payload=metadata)], wait=True)
        self.client.delete(self.chunks, models.FilterSelector(filter=self._filter(source_id)), wait=True)

        chunks = self._split(title, text)
        first_chunk_id = self._reserve_chunk_ids(len(chunks))

        for start in range(0, len(chunks), batch_size):
            texts = chunks[start:start + batch_size]
            passages = ["passage: " + title + "\n" + text for text in texts]
            if any(len(self.encoder.tokenizer.encode(passage)) > 512 for passage in passages):
                raise ValueError("Чанк превышает контекстное окно модели")

            points = []
            vectors = self.encoder.encode(passages, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False)

            for index, (chunk, vector) in enumerate(zip(texts, vectors), start):
                points.append(models.PointStruct(
                    id=first_chunk_id + index,
                    vector={"dense": vector.tolist(), "sparse": sparse(title + " " + chunk, self.sparse_encoder)},
                    payload={"article_id": source_id, "text": chunk, "chunk_index": index, "is_lead": index == 0})
                )

            self.client.upsert(self.chunks, points, wait=True)

        return len(chunks)

    def update_metadata(self, source_id, url):
        self.get_article(source_id)
        url = required(url, "url")
        if urlparse(url).scheme not in ("http", "https") or not urlparse(url).netloc:
            raise ValueError("url: требуется абсолютный HTTP(S) URL")
        self.client.set_payload(self.articles, payload={"url": url}, points=[article_id(source_id)], wait=True)

    def delete_article(self, source_id):
        self.get_article(source_id)
        point_id = article_id(source_id)
        self.client.delete(self.chunks, models.FilterSelector(filter=self._filter(point_id)), wait=True)
        self.client.delete(self.articles, models.PointIdsList(points=[point_id]), wait=True)

    def import_parquet(self, path, limit=1000, batch_size=32, checkpoint="russian_wikipedia.json"):
        if limit is not None:
            positive(limit, "limit")
        positive(batch_size, "batch_size", 256)

        path, checkpoint = Path(path).resolve(), Path(checkpoint)
        identity = {"path": str(path), "config": CONFIG}
        state = {"identity": identity, "next_row": 0}
        if checkpoint.exists():
            state = json.loads(checkpoint.read_text())
            if state["identity"] != identity:
                raise ValueError("Checkpoint не соответствует файлу или настройкам")

        parquet = pq.ParquetFile(path)
        if not {"id", "title", "url", "text"}.issubset(parquet.schema_arrow.names):
            raise ValueError("Parquet должен содержать id, title, url, text")

        processed, skipped, row_number = 0, 0, 0

        for batch in parquet.iter_batches(batch_size=batch_size, columns=["id", "title", "url", "text"]):
            for row in batch.to_pylist():
                row_number += 1
                if row_number <= state["next_row"]:
                    continue
                if limit is not None and processed + skipped >= limit:
                    return {"imported": processed, "skipped": skipped, "next_row": state["next_row"]}

                try:
                    self.put_article(row["id"], row["title"], row["url"], row["text"], mode="upsert", batch_size=batch_size)
                    processed += 1
                except ValueError as error:
                    with checkpoint.with_suffix(".errors.jsonl").open("a") as stream:
                        stream.write(json.dumps({"row": row_number, "id": row["id"], "error": str(error)}, ensure_ascii=False) + "\n")
                    skipped += 1

                state["next_row"] = row_number
                checkpoint.write_text(json.dumps(state, ensure_ascii=False, indent=2))

        return {"imported": processed, "skipped": skipped, "next_row": state["next_row"]}

    def retrieve(self, word, top_k=5, per_article=2, mode="hybrid"):
        word = required(word, "word")
        positive(top_k, "top_k", 100)
        positive(per_article, "per_article", 10)
        if mode not in ("hybrid", "dense"):
            raise ValueError("mode: hybrid или dense")

        if len(self.encoder.tokenizer.encode("query: " + word)) > 512:
            raise ValueError("Запрос превышает контекстное окно модели")

        candidates = []
        if mode == "hybrid":
            scroll_filter = models.Filter(should=[models.FieldCondition(key=field, match=models.MatchValue(value=normalize(word)))
                                                  for field in ("title_normalized", "title_base_normalized")])
            matches, _ = self.client.scroll(self.articles, limit=top_k, scroll_filter=scroll_filter)

            for article in matches:
                leads, _ = self.client.scroll(self.chunks, scroll_filter=self._filter(article.id, is_lead=True))
                candidates.append((leads[0], "title", None))

        vector = self.encoder.encode(["query: " + word], normalize_embeddings=True, show_progress_bar=False)[0].tolist()
        arguments = {"query": vector, "using": "dense"}
        if mode == "hybrid":
            arguments = {
                "prefetch": [
                    models.Prefetch(query=vector, using="dense", limit=top_k * 10),
                    models.Prefetch(query=sparse(word, self.sparse_encoder, is_query=True), using="sparse", limit=top_k * 10)
                ],
                "query": models.FusionQuery(fusion=models.Fusion.RRF)
            }

        groups = self.client.query_points_groups(
            self.chunks, group_by="article_id", limit=top_k * 2, group_size=per_article,
            with_payload=True, with_lookup=models.WithLookup(collection=self.articles), **arguments
        )

        for group in groups.groups:
            for hit in group.hits:
                candidates.append((hit, mode, hit.score))

        selected, seen, counts = [], set(), Counter()

        for point, method, score in candidates:
            payload = point.payload
            if point.id in seen or counts[payload["article_id"]] >= per_article:
                continue

            title = self.client.retrieve(self.articles, ids=[payload["article_id"]])[0].payload["title"]
            selected.append({"chunk_id": point.id, "title": title, "text": payload["text"], "method": method, "score": score})

            seen.add(point.id)
            counts[payload["article_id"]] += 1
            if len(selected) == top_k:
                break

        return {"query": word, "passages": selected}
