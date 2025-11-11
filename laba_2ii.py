import pandas as pd
import numpy as np
import matplotlib
# Установим неинтерактивный бэкенд 'Agg'.
# Он не пытается открыть окна, а рисует графики "в памяти", что предотвращает зависание.
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, confusion_matrix, classification_report
import warnings
from sklearn.svm import SVC # Добавлено для примера улучшения классификации

# Отключение предупреждений для более чистого вывода
warnings.filterwarnings('ignore')

# --- 1. Загрузка данных и первичный анализ ---
print("--- 1. Загрузка данных и первичный анализ ---")
try:
    df = pd.read_csv('train.csv') # Предполагается, что файл называется train.csv
except FileNotFoundError:
    print("Ошибка: Файл 'train.csv' не найден. Убедитесь, что файл находится в той же директории, что и скрипт.")
    exit()

print("Первые 5 строк датасесета:")
print(df.head())
print("\nИнформация о датасете:")
df.info()
print("\nКоличество пропущенных значений:")
print(df.isnull().sum())
print("\nСтатистика по числовым признакам:")
print(df.describe())

# --- 2. Предварительная обработка данных (Preprocessing) ---
print("\n--- 2. Предварительная обработка данных ---")

# Копируем датасет для обработки
df_processed = df.copy()

# Обработка признака 'Cabin'
df_processed[['Deck', 'CabinNum', 'Side']] = df_processed['Cabin'].str.split('/', expand=True)
df_processed.drop('Cabin', axis=1, inplace=True)


for col in ['HomePlanet', 'Destination', 'Deck', 'Side', 'CryoSleep', 'VIP']:
    if col in df_processed.columns:
        if df_processed[col].isnull().any():
            mode_val = df_processed[col].mode()[0]
            df_processed[col].fillna(mode_val, inplace=True)

# Преобразование булевых и целевых признаков в int (0/1)
df_processed['Transported'] = df_processed['Transported'].astype(int)
df_processed['CryoSleep'] = df_processed['CryoSleep'].astype(int)
df_processed['VIP'] = df_processed['VIP'].astype(int)

# Обработка пропущенных значений для числовых признаков (стратегия: медиана)
for col in ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'Age', 'CabinNum']:
    if col in df_processed.columns:
        df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
        if df_processed[col].isnull().any():
            median_val = df_processed[col].median()
            df_processed[col].fillna(median_val, inplace=True)


print("\nКоличество пропущенных значений после обработки:")
print(df_processed.isnull().sum())

# Определение числовых и категориальных признаков
numerical_features = [
    'Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck',
    'CabinNum', 'CryoSleep', 'VIP'
]
categorical_features = ['HomePlanet', 'Destination', 'Deck', 'Side']

# Удаляем признаки, которые не используются для обучения
df_processed.drop(['Name', 'PassengerId'], axis=1, inplace=True, errors='ignore')

# Очищаем списки признаков
numerical_features = [f for f in numerical_features if f in df_processed.columns]
categorical_features = [f for f in categorical_features if f in df_processed.columns]


# Создание ColumnTransformer для автоматической предобработки
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'
)

# --- 3. Задание 1: Разделение датасета на обучающую и тестовую выборки ---
print("\n--- 3. Задание 1: Разделение датасета ---")

# Для классификации
X_clf = df_processed.drop('Transported', axis=1)
y_clf = df_processed['Transported']

X_clf_train, X_clf_test, y_clf_train, y_clf_test = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)
print(f"Размер обучающей выборки для классификации: {X_clf_train.shape}")
print(f"Размер тестовой выборки для классификации: {X_clf_test.shape}")

# Для регрессии (предсказание RoomService)
X_reg = df_processed.drop(['RoomService'], axis=1)
y_reg = df_processed['RoomService']

if 'Transported' in X_reg.columns:
    X_reg = X_reg.drop('Transported', axis=1)

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)
print(f"Размер обучающей выборки для регрессии: {X_reg_train.shape}")
print(f"Размер тестовой выборки для регрессии: {X_reg_test.shape}")

# --- 4. Задание 2 и 3: Задача регрессии (предсказание RoomService) ---
print("\n--- 4. Задание 2 и 3: Задача регрессии (RoomService) ---")

# --- Базовая модель: Линейная регрессия ---
numerical_features_reg = [f for f in numerical_features if f != 'RoomService' and f in X_reg.columns]
categorical_features_reg = [f for f in categorical_features if f in X_reg.columns]

preprocessor_reg = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features_reg),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features_reg)
    ],
    remainder='passthrough'
)

reg_pipeline = Pipeline(steps=[('preprocessor', preprocessor_reg),
                               ('regressor', LinearRegression())])
reg_pipeline.fit(X_reg_train, y_reg_train)
y_reg_pred = reg_pipeline.predict(X_reg_test)

print("\nОценка Базовой Линейной регрессии (LinearRegression):")
print(f"  MAE: {mean_absolute_error(y_reg_test, y_reg_pred):.2f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_reg_test, y_reg_pred)):.2f}")
print(f"  R2: {r2_score(y_reg_test, y_reg_pred):.2f}")


# --- Улучшение регрессионной модели: Полиномиальная регрессия с Ridge (GridSearchCV) ---
print("\n--- Улучшение регрессионной модели: Ridge + Polynomial Features ---")

poly_reg_pipeline = Pipeline(steps=[('preprocessor', preprocessor_reg),
                                    ('poly', PolynomialFeatures(include_bias=False)),
                                    ('scaler', StandardScaler(with_mean=False)),
                                    ('regressor', Ridge())])

param_grid_reg = {
    'poly__degree': [1, 2], # Ограничиваем до 2 для скорости
    'regressor__alpha': [0.1, 1.0, 10.0]
}

grid_search_reg = GridSearchCV(poly_reg_pipeline, param_grid_reg, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
grid_search_reg.fit(X_reg_train, y_reg_train)

best_reg_model = grid_search_reg.best_estimator_
y_reg_pred_tuned = best_reg_model.predict(X_reg_test)

print(f"  Лучшие параметры: {grid_search_reg.best_params_}")
print("\nОценка Улучшенной регрессионной модели (Ridge + Poly):")
print(f"  MAE: {mean_absolute_error(y_reg_test, y_reg_pred_tuned):.2f}")
print(f"  RMSE: {np.sqrt(mean_squared_error(y_reg_test, y_reg_pred_tuned)):.2f}")
print(f"  R2: {r2_score(y_reg_test, y_reg_pred_tuned):.2f}")


# Визуализация результатов регрессии (СОХРАНЯЕМ В ФАЙЛ)
plt.figure(figsize=(10, 6))
plt.scatter(y_reg_test, y_reg_pred_tuned, alpha=0.3)
plt.plot([y_reg_test.min(), y_reg_test.max()], [y_reg_test.min(), y_reg_test.max()], 'r--', label='Идеальное предсказание')
plt.xlabel("Истинные значения RoomService")
plt.ylabel("Предсказанные значения RoomService")
plt.title("Истинные vs Предсказанные значения RoomService (Улучшенная Регрессия)")
plt.legend()
plt.savefig('график_регрессии.png')
plt.close() # Закрываем график, чтобы освободить ресурсы

print("\nГрафик регрессии сохранен в файл 'график_регрессии.png'.")


# --- 5. Задание 4 и 5: Задача классификации (предсказание Transported) ---
print("\n--- 5. Задание 4 и 5: Задача классификации (Transported) ---")

# --- Базовая модель: Логистическая регрессия ---
clf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                               ('classifier', LogisticRegression(random_state=42, max_iter=2000))])

clf_pipeline.fit(X_clf_train, y_clf_train)
y_clf_pred = clf_pipeline.predict(X_clf_test)

print("\nОценка Базовой Логистической регрессии (LogisticRegression):")
print(f"  Accuracy: {accuracy_score(y_clf_test, y_clf_pred):.4f}")
print("\nОтчет по классификации (Базовый):")
print(classification_report(y_clf_test, y_clf_pred))


# --- Улучшение классификационной модели: Логистическая регрессия с подбором гиперпараметров ---
print("\n--- Улучшение классификационной модели: LogisticRegression (GridSearchCV) ---")

# Используем StratifiedKFold для корректной кросс-валидации с классификацией
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_grid_clf = {
    'classifier__C': [0.1, 1.0, 10.0],
    'classifier__penalty': ['l1', 'l2'],
    'classifier__solver': ['liblinear', 'saga'],
    'classifier__class_weight': [None, 'balanced']
}

tuned_clf_pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                     ('classifier', LogisticRegression(random_state=42, max_iter=2000))])

grid_search_clf = GridSearchCV(tuned_clf_pipeline, param_grid_clf, cv=cv, scoring='f1', n_jobs=-1)
grid_search_clf.fit(X_clf_train, y_clf_train)

best_clf_model = grid_search_clf.best_estimator_
y_clf_pred_tuned = best_clf_model.predict(X_clf_test)

print(f"  Лучшие параметры: {grid_search_clf.best_params_}")
print("\nОценка Улучшенной классификационной модели (LogisticRegression Tuned):")
print(f"  Accuracy: {accuracy_score(y_clf_test, y_clf_pred_tuned):.4f}")
print("\nОтчет по классификации (Улучшенный):")
print(classification_report(y_clf_test, y_clf_pred_tuned))

# Визуализация матрицы ошибок (СОХРАНЯЕМ В ФАЙЛ)
cm_tuned = confusion_matrix(y_clf_test, y_clf_pred_tuned)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_tuned, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['Не Transported (0)', 'Transported (1)'],
            yticklabels=['Не Transported (0)', 'Transported (1)'])
plt.title('Матрица ошибок (Улучшенная Логистическая регрессия)')
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс')
plt.savefig('график_матрицы_ошибок.png')
plt.close() # Закрываем график

print("\nМатрица ошибок сохранена в файл 'график_матрицы_ошибок.png'.")
print("\n--- Выполнение скрипта завершено. Проверьте файлы PNG в директории. ---")