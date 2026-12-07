# TIGER на MovieLens 100K

Ляпин Алексей

По истории оценок модель предсказывает следующий фильм. На каждый запрос она возвращает десять разных ID из каталога. Просмотренные фильмы тоже участвуют в поиске.

[Отчёт](REPORT.md)

[Веса TIGER](weights/tiger.pt)

## Запуск

Из корня проекта на Python 3.11:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python prepare.py --with-bert4rec
python -m pytest -q
```

Данные MovieLens предоставляет GroupLens. Подготовка данных и модель BERT4Rec взяты из стартера курса. Архив данных и исходные веса BERT4Rec скачиваются при первом запуске.

## Как проверить вручную

1. В `submission.py` начни с `TIGER.fit` и `TIGER.recommend`. Квантование и коды фильмов находятся в `tokenizer.py`, обучение Transformer в `tiger_transformer.py`, поправка по истории в `token_context.py`, поиск по префиксам в `beam.py`.
2. Выполни первые две команды ниже. Сравни четыре числа с таблицей в отчёте. Полные значения сохранены в `results/test.json`.
3. Последняя команда показывает первый тестовый запрос. Цель имеет ID 102. Её места в луче по четырём шагам: 11, 15, 38 и 37. При полном переборе у TIGER она занимает 44-е место, у BERT4Rec 443-е.

```bash
python run.py --model tiger --tiger-weights weights/tiger.pt --split test
python run.py --model bert4rec --split test
python inspect_search.py --split test --query 1
```
