# Демо проект: Collaborative Filtering с FastAI

## Тема

Това е малък демонстрационен проект към презентацията **„Бази данни от
графи и графови анализи на големи данни"** (`../Grafovi_bazi_danni.pptx`).

Избраната задача от курса на [fast.ai](https://course.fast.ai/) е
**Collaborative Filtering** (препоръчителна система) — глава 8 на
fastbook. Това е една от каноничните задачи на курса и **пряко се
свързва с темата на презентацията**: препоръчителните системи (Netflix,
Amazon, Spotify — слайд 19) са класически случай на графови анализи и
node similarity (слайд 16). Презентацията обяснява графовия подход —
notebook-ът показва как същият проблем се решава с neural collaborative
filtering.

---

## Dataset

**MovieLens 100K** (GroupLens, 1998).

| Параметър | Стойност |
|---|---|
| Брой оценки | 100 000 |
| Брой потребители | 943 |
| Брой филми | 1 682 |
| Скала | 1–5 звезди (цели числа) |
| Период | септември 1997 – април 1998 |
| Формат | TSV (tab-separated) |
| Размер | ~5 MB (сваляне), ~2 MB (ratings.csv) |
| Източник | https://grouplens.org/datasets/movielens/100k/ |
| Сваляне | Автоматично чрез `untar_data(URLs.ML_100k)` |

Датасетът е **еталон в академичната литература** за препоръчителни
системи от 1998 г. насам. Размерът му е малък — подходящ за обучение
дори на обикновен лаптоп без GPU.

---

## Модели

Тренираме и сравняваме **два модела**:

### 1. Dot-Product модел (matrix factorization + bias)

```python
learn = collab_learner(dls, n_factors=50, y_range=(0, 5.5))
learn.fit_one_cycle(5, 5e-3, wd=0.1)
```

- **Архитектура:** два embedding слоя (user, movie) с по 50 измерения
  + bias вектори; предсказване = скаларно произведение + bias.
- **Това е математически еквивалент на Node2Vec** върху двуделен
  user-movie граф.

### 2. Neural Net модел

```python
learn = collab_learner(dls, use_nn=True, layers=[100, 50], y_range=(0, 5.5))
learn.fit_one_cycle(5, 5e-3, wd=0.1)
```

- **Архитектура:** embeddings → concat → fully-connected `[100, 50]`
  с ReLU + dropout → regression output.
- Позволява **нелинейни взаимодействия** между user и movie свойства.

| Hyperparameter | Dot-Product | Neural Net |
|---|---|---|
| Embedding size | 50 | auto (≈74 user, 102 movie) |
| Hidden layers | — | `[100, 50]` |
| Epochs | 5 | 5 |
| Learning rate | 5e-3 | 5e-3 |
| Weight decay | 0.1 | 0.1 |
| Batch size | 64 (default) | 64 (default) |
| Loss | MSELoss | MSELoss |

---

## Резултати

Очаквани стойности (MovieLens 100K, 80/20 train/valid split):

| Модел | Valid MSE | Valid RMSE | Време |
|---|---|---|---|
| Dot-Product (5 epochs) | ~0.77 | ~0.88 | ~1 мин (CPU) |
| Neural Net `[100,50]` (5 epochs) | ~0.73 | ~0.85 | ~2 мин (CPU) |

Допълнителни изходи:

- **Топ-10 препоръки** за избран потребител.
- **PCA визуализация** на movie embeddings → видими клъстери по жанр
  (подобно на community detection в графов подход).
- **Loss curves** за двата модела.

---

## Връзка с графовите анализи

Collaborative filtering е **изоморфна задача** на анализ на двуделен
граф **User — RATED → Movie**. Виж таблицата:

| Концепция в CF | Концепция в графов подход |
|---|---|
| User/Movie embedding vector | Node embedding (Node2Vec, fastRP) |
| Dot-product similarity | Cosine similarity между върхове |
| Матрица на фактори | Adjacency matrix + SVD |
| Препоръка = top-K predictions | `gds.nodeSimilarity` в Neo4j GDS |
| Cold-start проблем | Нови възли без ребра |

В Neo4j същата задача би изглеждала така:

```cypher
// Зареждане на ratings като граф
LOAD CSV WITH HEADERS FROM 'ratings.csv' AS row
MATCH (u:User {id:row.userId}), (m:Movie {id:row.movieId})
CREATE (u)-[:RATED {score: toFloat(row.rating)}]->(m);

// Препоръки чрез node similarity
CALL gds.nodeSimilarity.stream('userMovieGraph',
  {topK: 10, similarityCutoff: 0.5})
YIELD node1, node2, similarity
RETURN gds.util.asNode(node1).name AS from_user,
       gds.util.asNode(node2).title AS rec_movie,
       similarity
ORDER BY similarity DESC LIMIT 10;
```

---

## Как се изпълнява

### Вариант 1: Google Colab (препоръчително, безплатен GPU)

1. Качете `collab_filtering.ipynb` в Colab.
2. Runtime → Change runtime type → GPU.
3. Runtime → Run all.

### Вариант 2: Локално

```bash
cd fastai_demo
pip install -r requirements.txt
jupyter notebook collab_filtering.ipynb
```

Първото изпълнение сваля MovieLens в `~/.fastai/data/ml-100k/`
(~5 MB). Всички следващи стартирания използват кеша.

---

## Структура на файловете

```
fastai_demo/
├── collab_filtering.ipynb     # Основен Jupyter notebook
├── README.md                  # Този файл
└── requirements.txt           # fastai, pandas, matplotlib, scikit-learn
```

---

## Източници

- Howard, J. & Gugger, S. *Deep Learning for Coders with fastai and
  PyTorch*, Chapter 8: Collaborative Filtering Deep Dive (2020).
- Harper, F. M. & Konstan, J. A. *The MovieLens Datasets: History and
  Context.* ACM TiiS 5(4) (2015).
- FastAI course: <https://course.fast.ai/>
- Neo4j Graph Data Science: <https://neo4j.com/docs/graph-data-science/>
