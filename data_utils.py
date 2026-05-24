import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

def load_and_prepare_data():
    # Генерация по условию
    X, y = make_classification(n_samples=500, n_features=2, n_redundant=0, n_informative=2, random_state=42, n_clusters_per_class=1)
    # Разделение со стратификацией
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    # Нормализация (Z-score) по обучающей выборке
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    X_train_norm = (X_train - mean) / (std + 1e-8)
    X_test_norm = (X_test - mean) / (std + 1e-8)
    return X_train_norm, X_test_norm, y_train, y_test

# Генератор синтетических данных
def generate_linear(n=300, centers=[(-2,0), (2,0)], noise=0.1):
    """Линейно разделимые два гауссовых облака"""
    X = []
    y = []
    for label, center in enumerate(centers):
        points = np.random.randn(n//2, 2) * noise + center
        X.append(points)
        y.append([label]*len(points))
    X = np.vstack(X)
    y = np.hstack(y)
    return X, y

def generate_xor(n=300, noise=0.1):
    """XOR – нелинейно разделимая задача"""
    X = np.random.uniform(-1, 1, (n, 2))
    y = np.logical_xor(X[:,0] > 0, X[:,1] > 0).astype(int)
    # шум: переворачиваем метку с вероятностью noise
    flip = np.random.rand(n) < noise
    y[flip] = 1 - y[flip]
    return X, y

def generate_circle(n=300, radius=10, noise=0.1):
    """Точки внутри/снаружи круга"""
    X = np.random.uniform(-1.5, 1.5, (n, 2))
    y = (X[:,0]**2 + X[:,1]**2 < radius**2).astype(int)
    flip = np.random.rand(n) < noise
    y[flip] = 1 - y[flip]
    return X, y
    