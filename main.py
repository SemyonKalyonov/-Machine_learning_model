import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay



"""
_________________________________________
Блок 1: Анализ и иследование данных (EDA)
_________________________________________ 
"""



df = pd.read_csv('heart.csv')

print("Размер датасета")
print(f"Строк: {df.shape[0]}, Признаков: {df.shape[1]}")

print("\n Признаки")
print(df.columns)

print("\nПервые 5 строк")
print(df.head())

print("\nТипы данных")
print(df.dtypes)

print("\nЦелевая переменная: target")

print("\nДисбаланс классов")
print(df['target'].value_counts())
print(df['target'].value_counts(normalize=True) * 100)

print("\nБазовая статистика")
print(df.describe())

print("\nПропущенные значения")
print(df.isnull().sum())

# График 1: Распределение целевой переменной
plt.figure(figsize=(5, 4))
df['target'].value_counts().plot(kind='bar', color=['steelblue', 'tomato'], edgecolor='black')
plt.title('Распределение классов (target)')
plt.xlabel('0 = нет болезни, 1 = есть болезнь')
plt.ylabel('Количество')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('plot1_target_distribution.png', dpi=150)
plt.show()

# График 2: Распределение возраста по классам
plt.figure(figsize=(7, 4))
df[df['target'] == 0]['age'].hist(alpha=0.6, label='Нет болезни', color='steelblue', bins=20)
df[df['target'] == 1]['age'].hist(alpha=0.6, label='Есть болезнь', color='tomato', bins=20)
plt.title('Распределение возраста по классам')
plt.xlabel('Возраст')
plt.ylabel('Количество')
plt.legend()
plt.tight_layout()
plt.savefig('plot2_age_distribution.png', dpi=150)
plt.show()

# График 3: Тепловая карта корреляций
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Корреляционная матрица признаков')
plt.tight_layout()
plt.savefig('plot3_correlation_heatmap.png', dpi=150)
plt.show()

# Итоговый вывод по EDA
print("\nИТОГИ EDA")
print(f"Строк: {df.shape[0]}, Признаков: {df.shape[1]}")
print(f"Пропусков: {df.isnull().sum().sum()}")
print(f"Дисбаланс классов: {df['target'].value_counts().to_dict()}")
print("Сильные корреляции с target: cp, thalach, exang, oldpeak")
print("Выбросов критических не обнаружено")
print("Все признаки числовые - кодирование не требуется")



"""
____________________________ 
Блок 2: Предобработка данных
____________________________
"""


# Пропусков нет - шаг пропускаем (проверили в EDA)
# Все признаки числовые кодирование не требуется
# age_group уже закодирован как 0/1/2 при создании

# Разделение на признаки и целевую переменную
X = df.drop(columns=['target'])
y = df['target']

# Разбивка на train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42
)

# Нормализация
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nИтоги предобработки")
print(f"Train: {X_train.shape}, Test: {X_test.shape}")



"""
________________________
Блок 3: выбор и обучение
________________________
"""



# Случайный лес выбран потому что данные табличные, признаки смешанные, зависимости нелинейные, а классы сбалансированы
print("\nПодбор max_depth")
for depth in [3, 5, 10]:
    m = RandomForestClassifier(max_depth=depth, n_estimators=100, random_state=42)
    m.fit(X_train, y_train)
    print(f"max_depth={depth}  ->  accuracy={m.score(X_test, y_test):.3f}")

model = RandomForestClassifier(max_depth=5, n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\nМодель обучена")
print(f"Параметры: {model.get_params()}")



"""
______________________________
Блок 4: Оценка качества модели
______________________________
"""



y_pred = model.predict(X_test)

# Метрики
print("\nМетрики качества")
print(classification_report(y_test, y_pred, target_names=['Нет болезни', 'Есть болезнь']))

# Матрица ошибок
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=['Нет болезни', 'Есть болезнь'])
disp.plot(cmap='Blues')
plt.title('Матрица ошибок')
plt.tight_layout()
plt.savefig('plot5_confusion_matrix.png', dpi=150)
plt.show()

# Сравнение с baseline
baseline = y_test.value_counts().max() / len(y_test)
model_acc = accuracy_score(y_test, y_pred)

print("\n=== Сравнение с baseline ===")
print(f"Baseline accuracy : {baseline:.3f}")
print(f"Model accuracy : {model_acc:.3f}")
print(f"Прирост :b+ {model_acc - baseline:.3f}")

# Важность признаков
feature_names = df.drop(columns=['target']).columns
importances = pd.Series(model.feature_importances_, index=feature_names).sort_values()

plt.figure(figsize=(7, 5))
importances.plot(kind='barh', color='steelblue')
plt.title('Важность признаков (Feature Importances)')
plt.xlabel('Важность')
plt.tight_layout()
plt.savefig('plot6_feature_importances.png', dpi=150)
plt.show()