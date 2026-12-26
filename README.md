> **Updated Flagship Version / Обновлённая единая версия:** This prototype has been upgraded and unified into **[CreditPulse Desktop v2.2.0 — Pro Edition](https://github.com/odilovsarvarbek2003-max/creditpulse-desktop)** — offline Windows `.exe`, **ROC-AUC = 0.8803**, SHAP explainability, DuckDB SQL reconciliation, 10,000-scenario Monte Carlo stress test, Excel export, PDF Memo, and UZ/RU/EN interface.

# Credit Scoring Prototype

Базовый прототип модели кредитного скоринга на открытых данных для проверки гипотез оценки кредитного риска.

## Основные детали
- **Данные:** открытый набор данных `credit-g` (German Credit, 1000 записей) с разделением на обучающую и тестовую выборки (`80/20`, стратифицированное разбиение).
- **Предобработка:** обработка пропусков, масштабирование числовых признаков (`StandardScaler`) и кодирование категориальных признаков (`OneHotEncoder`) через `scikit-learn` `Pipeline`.
- **Модели и результаты (`Test ROC-AUC`):**
  - `LogisticRegression`: **`0.8040`**
  - `RandomForestClassifier`: `0.7813`

## Как запустить
1. Клонируйте репозиторий или откройте ноутбук в Google Colab.
2. Установите зависимости: `pip install scikit-learn pandas numpy`.
3. Запустите ячейки ноутбука для обучения и оценки моделей.

## Статус проекта
Учебный/исследовательский прототип (baseline) для дальнейшего развития признаков, калибровки вероятностей и валидации стабильности.

## Презентация проекта
- [Pitch Deck (5 слайдов, PDF)](./pitch_deck.pdf)
