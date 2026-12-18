#set page(
  paper: "presentation-16-9",
  margin: (x: 18mm, y: 14mm),
  fill: rgb("#ffffff"),
  footer: context [
    #set text(size: 9pt, fill: luma(130))
    #if counter(page).get().first() > 1 [
      Команда «Машинисты» – анализ тональности IMDb Reviews
      #h(1fr)
      Слайд #counter(page).display() из #counter(page).final().first()
    ]
  ],
)

#set text(
  font: ("PT Sans", "Helvetica Neue", "Arial"),
  size: 14.5pt,
  fill: rgb("#0f172a"),
  lang: "ru",
  region: "RU",
)

#set par(leading: 0.55em, spacing: 0.7em)

#let slide-title(title, subtitle: none) = {
  text(size: 21pt, weight: "bold", fill: rgb("#1e3a8a"))[#title]
  if subtitle != none {
    linebreak()
    text(size: 12pt, fill: rgb("#475569"))[#subtitle]
  }
  v(0.2em)
  line(length: 100%, stroke: 1.2pt + rgb("#dbeafe"))
  v(0.5em)
}

#let card(body, accent: rgb("#2563eb"), bg: rgb("#f8fafc")) = box(
  width: 100%,
  fill: bg,
  stroke: (left: 3pt + accent, rest: 0.5pt + rgb("#e2e8f0")),
  radius: 3pt,
  inset: 10pt,
)[#body]

#align(center + horizon)[
  #text(size: 12pt, fill: rgb("#2563eb"), weight: "bold")[
    УНИВЕРСИТЕТ ИТМО · МАШИННОЕ ОБУЧЕНИЕ · НАПРАВЛЕНИЕ 2.3 B
  ]
  #v(0.7em)
  #text(size: 28pt, weight: "bold", fill: rgb("#0f172a"))[
    Анализ тональности киноотзывов на наборе данных IMDb Reviews
  ]
  #v(0.5em)
  #text(size: 15pt, fill: rgb("#475569"))[
    Сравнение классических моделей, ансамблей и нейросети PyTorch MLP
  ]
  #v(1.6em)
  #box(
    width: 82%,
    fill: rgb("#f8fafc"),
    stroke: 0.7pt + rgb("#cbd5e1"),
    radius: 5pt,
    inset: 12pt,
  )[
    #set text(size: 12pt)
    *Команда «Машинисты»:* Шаманина В. М. R3336 · Соколова С. В. R3335 · Чурбанов Н. Д. R3335 · Насибов С. М. R3337 · Новиков-Ахбабович Д. R3340 \
    #v(0.35em)
    *Куратор:* Поляк Марк Дмитриевич
  ]
]

#pagebreak()

#slide-title(
  "Задача, данные и защита от утечки",
  subtitle: "Бинарная классификация 50 000 англоязычных отзывов по метрике F1-macro",
)

#grid(
  columns: (1fr, 1.05fr),
  gutter: 16pt,
  [
    #card(accent: rgb("#2563eb"))[
      *Постановка и метрика*
      - Вход – текст рецензии, выход – класс positive или negative.
      - Классы сбалансированы по 25 000 записей, поэтому главная метрика – F1-macro.
      - Средняя длина текста до очистки – 231,16 слова, HTML-теги `<br />` встретились в 29 200 отзывах.
    ]
    #v(0.6em)
    #card(accent: rgb("#0f766e"))[
      *Базовые ориентиры на validation*
      - Dummy majority по частому классу: F1-macro = 0.3342.
      - Baseline LogReg на 30 000 униграмм: F1-macro = 0.8977.
    ]
  ],
  [
    #card(accent: rgb("#d97706"), bg: rgb("#fffbeb"))[
      *Очистка и сплиты без утечки*
      #table(
        columns: (1.5fr, 1fr),
        stroke: 0.5pt + rgb("#fde68a"),
        inset: 6pt,
        [*Этап*], [*Объем*],
        [Исходный CSV], [50 000],
        [Удалено дублей и конфликтов], [422],
        [Train 80%], [39 662],
        [Validation 10%], [4 958],
        [Test 10%], [4 958],
      )
      #v(0.4em)
      TF-IDF и SVD обучаются только на train, отсутствие пересечений проверяется в `02_preprocessing.ipynb`.
    ]
  ],
)

#pagebreak()

#slide-title(
  "Подбор текстовых признаков на validation",
  subtitle: "Проверка биграмм, сублинейного TF и ручных статистик при фиксированной LogReg C=1",
)

#grid(
  columns: (1.25fr, 1fr),
  gutter: 16pt,
  [
    #image("results/fig_ablation.png", width: 100%)
  ],
  [
    #card(accent: rgb("#2563eb"))[
      *Что дало прирост*
      - Переход к 50 000 1–2 грамм и `sublinear_tf=True` поднял F1-macro с 0.8975 до 0.9052.
      - Биграммы локально учитывают порядок слов вроде `not good`; словарь ограничен, так как он растет квадратично.
    ]
    #v(0.6em)
    #card(accent: rgb("#dc2626"), bg: rgb("#fef2f2"))[
      *Что не сработало*
      - Пять ручных статистик – длина, число знаков `!` и `?`, доля caps и отрицаний – снизили метрику до 0.9038.
      - Для линейных моделей и MLP оставлен чистый TF-IDF.
    ]
  ],
)

#pagebreak()

#slide-title(
  "Сравнение моделей на test и обучение нейросети",
  subtitle: "Параметры выбраны на validation, отложенный test запущен один раз",
)

#grid(
  columns: (1.08fr, 1fr),
  gutter: 14pt,
  [
    #image("results/fig_model_comparison.png", width: 100%)
    #v(0.3em)
    #set text(size: 11pt)
    *Тройка лидеров на test:* PyTorch MLP 0.9199 · Voting hard 0.9140 · LinearSVC 0.9130. Линейные модели и голосование учатся за 0.6–1.6 с.
  ],
  [
    #image("results/fig_mlp_training.png", width: 100%)
    #v(0.3em)
    #card(accent: rgb("#059669"), bg: rgb("#ecfdf5"))[
      #set text(size: 11.5pt)
      *Архитектура и ранняя остановка MLP* \
      Полносвязная сеть 50 000 – 128 – 1, Dropout = 0.45, AdamW. Лучшая эпоха на validation – вторая при F1-macro = 0.9167, дальше растет переобучение.
    ]
  ],
)

#pagebreak()

#slide-title(
  "Матрица ошибок и разбор промахов на test",
  subtitle: "397 ошибок из 4 958 отзывов: доля ошибок 8.01%, длина верных и ошибочных текстов близка",
)

#grid(
  columns: (0.85fr, 1.25fr),
  gutter: 16pt,
  [
    #image("results/fig_confusion_matrix.png", width: 95%)
  ],
  [
    #set text(size: 13pt)
    #card(accent: rgb("#2563eb"))[
      *Баланс классов на test*
      - Negative: precision = 0.9313, recall = 0.9061, F1 = 0.9185
      - Positive: precision = 0.9092, recall = 0.9337, F1 = 0.9213
    ]
    #v(0.45em)
    #card(accent: rgb("#d97706"), bg: rgb("#fffbeb"))[
      *Основные причины 20 топ-ошибок в `error_analysis.csv`*
      - Шум разметки IMDb: хвалебный отзыв на 52 слова со словами `great movie` и `loved it` отмечен как negative.
      - Ирония и трэш-кино: в отзыве на `Jack Frost 2` зритель хвалит нелепую игру, но MLP видит негатив и ставит 0.013.
      - Длинные пересказы на 600–650 слов, где цитаты мрачных сцен заглушают вывод автора.
    ]
  ],
)

#pagebreak()

#slide-title(
  "Ключевые решения и итоги проекта",
  subtitle: "Что сработало, от чего отказались и что можно улучшить дальше",
)

#grid(
  columns: (1fr, 1fr),
  gutter: 14pt,
  [
    #card(accent: rgb("#059669"), bg: rgb("#ecfdf5"))[
      *Итоговый результат*
      - На отложенном `test` нейросеть PyTorch MLP дала F1-macro = 0.9199 и ROC-AUC = 0.9736, это на +0.0224 выше baseline.
      - Быстрая замена без GPU – `Voting hard` с 0.9140 за 1.6 с или `LinearSVC` с 0.9130 за 0.6 с.
    ]
    #v(0.55em)
    #card(accent: rgb("#2563eb"))[
      *Структура кода*
      - Функции вынесены в `src/`, все параметры собраны в начале ноутбуков, повторов текстов между сплитами нет.
    ]
  ],
  [
    #card(accent: rgb("#dc2626"), bg: rgb("#fef2f2"))[
      *Что не сработало*
      - Ручные статистики текста снизили качество `LogReg` на 0.0014.
      - Сжатие SVD до 150 компонент для деревьев потеряло важные биграммы и проиграло линейным моделям до 7–8 пунктов.
    ]
    #v(0.55em)
    #card(accent: rgb("#475569"))[
      *Куда двигаться дальше*
      - TF-IDF и MLP не видят порядок всего текста; следующий шаг – трансформер `BERT` с двунаправленным вниманием и головой на `[CLS]`.
    ]
  ],
)
