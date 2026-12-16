import numpy as np
import pandas as pd
from matplotlib import pyplot as plt


pd.set_option("display.precision", 2)

# Чтение данных

data = pd.read_csv(r'C:\Users\lopat\PycharmProjects\lab1\titanic_train.csv', index_col='PassengerId')
print(data.head(5))

print("\n")
print("data.describe()")
print(data.describe())


# Фильтрация: пассажиры из Cherbourg (Embarked = C) с Fare > 200

print("\n")
print("Пассажиры из Cherbourg с Fare > 200:")
print(data[(data['Embarked'] == 'C') & (data.Fare > 200)].head())

print("\n")
print("Отсортировано по Fare (убывание):")
print(data[(data['Embarked'] == 'C') &
           (data['Fare'] > 200)].sort_values(by='Fare',
                                             ascending=False).head())


# Добавление нового признака Age_category

def age_category(age):
    '''
    < 30 -> 1
    >= 30, <55 -> 2
    >= 55 -> 3
    '''
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3

data['Age_category'] = data['Age'].apply(age_category)


# 1. Сколько мужчин / женщин было на борту?

print("\n")
print("1. Количество мужчин и женщин на борту:")
print(data['Sex'].value_counts())


# 2. Распределение Pclass по полу. Сколько во 2-м классе?

print("\n")
print("2. Распределение Pclass по полу:")
print(pd.crosstab(data['Pclass'], data['Sex']))
print("Мужчин во 2 классе:", data[(data['Pclass'] == 2) & (data['Sex'] == 'male')].shape[0])
print("Всего во 2 классе:", data[data['Pclass'] == 2].shape[0])


# 3. Медиана и стандартное отклонение Fare

print("\n")
print("3. Статистика по Fare:")
print(f"Медиана: {data['Fare'].median():.2f}")
print(f"Стандартное отклонение: {data['Fare'].std():.2f}")

# 4. Средний возраст выживших выше, чем у умерших?

print("\n")
print("4. Средний возраст по выживаемости:")
print(data.groupby('Survived')['Age'].mean())


# 5. Доли выживших среди молодых (<30) и пожилых (>60)

print("\n")
print("5. Доли выживших по возрастным группам:")
young_survived = data[data['Age'] < 30]['Survived'].mean() * 100
old_survived = data[data['Age'] > 60]['Survived'].mean() * 100
print(f"Молодые (<30): {young_survived:.1f}%")
print(f"Пожилые (>60): {old_survived:.1f}%")


# 6. Женщины выживали чаще мужчин?

print("\n")
print("6. Доли выживших по полу:")
print(data.groupby('Sex')['Survived'].mean() * 100)


# 7. Самое популярное имя среди мужчин

print("\n")
print("7. Популярные имена среди мужчин:")
male_names = data[data['Sex'] == 'male']['Name'].str.extract(r'Mr\.\s*(\w+)')[0]
print(male_names.value_counts().head(10))

# 8. Средний возраст по Pclass и полу

print("\n")
print("8. Средний возраст по Pclass и полу:")
print(data.groupby(['Pclass', 'Sex'])['Age'].mean().unstack())
print("\nСредний возраст по Pclass:")
print(data.groupby('Pclass')['Age'].mean())