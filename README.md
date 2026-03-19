# Cops and Robbers on Graphs

Проект для курсовой работы МФТИ: симуляция игры **«Копы и грабитель» (Cops and Robbers)** на графах с верификацией свойств случайных графов модели Эрдёша—Реньи G(n, p).

## Структура проекта

```
├── main.py                         # CLI-точка входа (все подкоманды)
├── check_connectivity.py           # Старый скрипт проверки связности
├── requirements.txt
│
├── cops_and_robbers/               # Ядро игры
│   ├── game.py                     #   Движок игры (правила, игровой цикл)
│   ├── strategies.py               #   Стратегии (Random, GreedyCop, GreedyRobber)
│   └── cop_number.py               #   Вычисление cop number (dismantling + brute-force)
│
├── graphs/                         # Работа с графами
│   ├── generators.py               #   Генерация: G(n,p), мультиграфы, ориент./неориент.
│   ├── analysis.py                 #   Анализ: связность, компоненты
│   └── verification.py             #   Верификация: фазовый переход, корреляция с теорией
│
├── visualization/                  # Визуализация
│   ├── static.py                   #   Статические картинки графов
│   └── animation.py                #   Анимация партии (GIF/MP4)
│
└── experiments/                    # Результаты экспериментов (автогенерация)
    └── YYYY-MM-DD_HHMMSS_<cmd>/    #   Папка эксперимента
        ├── params.json             #     Параметры запуска
        ├── output.txt              #     Консольный вывод
        ├── results.json            #     Структурированные результаты
        └── *.png                   #     Графики (если есть)
```

## Установка

```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

## Подкоманды CLI

### 1. `simulate` — симуляция партии

```bash
# Одна партия: 1 коп (greedy) vs грабитель (greedy) на случайном графе
python main.py simulate --n 20 --p 0.2 --cops 1

# На именованном графе Петерсена
python main.py simulate --graph petersen --cops 1

# Батч из 100 партий для статистики
python main.py simulate --n 30 --p 0.25 --cops 2 --batch 100

# С анимацией (сохранить GIF)
python main.py simulate --n 15 --p 0.3 --cops 1 --animate --out game.gif
```

**Стратегии:**
| Ключ | Описание |
|------|----------|
| `random` | Все ходы равномерно случайны |
| `greedy_cop` | Коп идёт к грабителю по кратчайшему пути (BFS) |
| `greedy_robber` | Грабитель максимизирует расстояние до ближайшего копа |

### 2. `cop-number` — вычисление cop number

```bash
# Cop number графа Петерсена (ответ: 1, т.к. cop-win)
python main.py cop-number --graph petersen

# Случайный граф (brute-force для n ≤ 15)
python main.py cop-number --n 12 --p 0.3 --max-cops 4
```

### 3. `connectivity` — отчёт о связности

```bash
python main.py connectivity --n 200 --p 0.03
python main.py connectivity --n 100 --p 0.1 --directed --out graph.png
```

### 4. `verify` — верификация свойств случайного графа

Запускает три проверки:
1. **Связность** — связен ли граф, сравнение с порогом p_c = ln(n)/n
2. **Фазовый переход** — кривая доли связных графов при разных p, оценка порога
3. **Корреляция с теорией** — число рёбер, средняя степень, распределение степеней vs Binomial(n-1, p)

```bash
# Базовая проверка (n=100, p = 1.5·ln(n)/n)
python main.py verify --n 100

# С графиком и увеличенной статистикой
python main.py verify --n 200 --num-trials 100 --out report.png

# Конкретное значение p
python main.py verify --n 500 --p 0.01 --num-trials 200
```

## Именованные графы

Доступны через `--graph <имя>` в командах `simulate` и `cop-number`:

| Имя | Граф | n | Cop number |
|-----|------|---|------------|
| `petersen` | Граф Петерсена | 10 | 1 |
| `complete5` | K_5 | 5 | 1 |
| `complete10` | K_10 | 10 | 1 |
| `cycle8` | C_8 | 8 | 1 |
| `cycle16` | C_16 | 16 | 1 |
| `grid4x4` | Решётка 4x4 | 16 | 2 |
| `hypercube` | 4D гиперкуб | 16 | 2 |
| `dodecahedron` | Додекаэдр | 20 | 1 |

## Сохранение экспериментов

Каждый запуск автоматически сохраняет результаты в `experiments/`. Структура папки эксперимента:

- **params.json** — все аргументы командной строки
- **output.txt** — полный консольный вывод
- **results.json** — структурированные числовые результаты (для постобработки)
- **\*.png** — графики (фазовый переход, визуализация графа и т.д.)

Отключить автосохранение: `--no-save`.

## Теоретическая справка

### Модель G(n, p) Эрдёша—Реньи
- Каждое из C(n,2) возможных рёбер добавляется независимо с вероятностью p
- **Порог связности:** p_c = ln(n) / n — при p > p_c граф почти наверное связен
- **Средняя степень:** (n-1) · p
- **Распределение степеней:** Binomial(n-1, p), при больших n аппроксимируется Пуассоном

### Cops and Robbers
- Игра на неориентированном связном графе: k копов vs 1 грабитель
- Ходят поочерёдно: копы → грабитель. Можно остаться на месте
- **Cop number** c(G) — минимальное k для гарантированной поимки
- Граф **cop-win** (c(G) = 1) ⟺ граф dismantlable (последовательно удаляются corner-вершины)

## Зависимости

- `networkx` — графы и алгоритмы
- `matplotlib` — визуализация
- `numpy` — числовые вычисления
- `scipy` — статистика (корреляция Пирсона, биномиальное распределение)
- `pillow` — сохранение анимации в GIF
