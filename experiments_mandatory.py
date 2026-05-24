import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_and_prepare_data
from perceptron import Perceptron
from visualization import plot_loss_curves, plot_decision_boundary, save_current_fig
from metrics import accuracy


def basic_experiment():
    """Базовое обучение с η=0.1, batch=32, эпохи=100"""
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    model = Perceptron()
    model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batch_size=32, verbose=True)
    plot_loss_curves(model.train_losses, model.val_losses, title="Basic experiment: loss curves")

    train_acc = accuracy(y_train, model.predict(X_train))
    test_acc = accuracy(y_test, model.predict(X_test))
    print(f"Basic experiment - Train accuracy: {train_acc:.4f}, Test accuracy: {test_acc:.4f}")

    plot_decision_boundary(model, X_train, y_train, title="Decision boundary (train set)")
    return model, train_acc, test_acc


def learning_rate_experiment():
    """Эксперимент: влияние скорости обучения η = 0.001, 0.01, 0.5, 1.0"""      # проверка сходимости
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    lrs = [0.001, 0.01, 0.5, 1.0]
    results = {}

    plt.figure(figsize=(12, 8))
    for lr in lrs:
        print(f"\n--- Training with lr={lr} ---")
        model = Perceptron()
        model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=lr, batch_size=32, verbose=False)
        train_acc = accuracy(y_train, model.predict(X_train))
        test_acc = accuracy(y_test, model.predict(X_test))
        results[lr] = {'train_acc': train_acc, 'test_acc': test_acc, 'losses': (model.train_losses, model.val_losses)}
        plt.plot(model.train_losses, label=f"train lr={lr}")
        plt.plot(model.val_losses, '--', label=f"val lr={lr}")

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Learning rate comparison')
    plt.legend()
    plt.grid(True)
    save_current_fig('learning_rate_comparison')

    # Таблица результатов
    print("\n=== Accuracy table for learning rates ===")
    print(f"{'lr':<8} {'Train acc':<12} {'Test acc':<12}")
    for lr, res in results.items():
        print(f"{lr:<8} {res['train_acc']:.4f}       {res['test_acc']:.4f}")

    return results


def batch_size_experiment():
    """Эксперимент: влияние размера батча 1, 16, 64, 256"""
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    batch_sizes = [1, 16, 64, 256]
    results = {}

    plt.figure(figsize=(12, 8))
    for bs in batch_sizes:
        print(f"\n--- Training with batch_size={bs} ---")
        model = Perceptron()
        model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batch_size=bs, verbose=False)
        train_acc = accuracy(y_train, model.predict(X_train))
        test_acc = accuracy(y_test, model.predict(X_test))
        results[bs] = {'train_acc': train_acc, 'test_acc': test_acc, 'losses': (model.train_losses, model.val_losses)}
        plt.plot(model.train_losses, label=f"train bs={bs}")
        plt.plot(model.val_losses, '--', label=f"val bs={bs}")

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Batch size comparison')
    plt.legend()
    plt.grid(True)
    save_current_fig('batch_size_comparison')

    print("\n Accuracy table for batch sizes ")
    print(f"{'batch_size':<12} {'Train acc':<12} {'Test acc':<12}")
    for bs, res in results.items():
        print(f"{bs:<12} {res['train_acc']:.4f}       {res['test_acc']:.4f}")

    return results


def init_experiment():
    """Эксперимент: инициализация весов (нули, малые случайные, большие)"""
    X_train, X_test, y_train, y_test = load_and_prepare_data()

    class CustomPerceptron(Perceptron):         # модифицируем класс Perceptron, чтобы можно было задать инициализацию
        def __init__(self, init_type='small_random', **kwargs):
            super().__init__(**kwargs)
            self.init_type = init_type

        def _initialize_weights(self, d):
            if self.init_type == 'zeros':
                return np.zeros(d), 0.0
            elif self.init_type == 'small_random':
                return np.random.randn(d) * 0.01, 0.0
            elif self.init_type == 'large_random':
                return np.random.randn(d) * 10.0, 0.0
            else:
                return super()._initialize_weights(d)

        def fit(self, X_train, y_train, X_val, y_val, **kwargs):
            d = X_train.shape[1]
            self.w, self.b = self._initialize_weights(d)
            super().fit(X_train, y_train, X_val, y_val, **kwargs)
            pass

    init_types = ['zeros', 'small_random', 'large_random']
    results = {}

    plt.figure(figsize=(12, 8))
    for init in init_types:
        print(f"\n--- Training with initialization: {init} ---")
        model = Perceptron()
        d = X_train.shape[1]
        if init == 'zeros':
            model.w = np.zeros(d)
            model.b = 0.0
        elif init == 'small_random':
            model.w = np.random.randn(d) * 0.01
            model.b = 0.0
        elif init == 'large_random':
            model.w = np.random.randn(d) * 10.0
            model.b = 0.0

        model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batch_size=32, verbose=False)
        train_acc = accuracy(y_train, model.predict(X_train))
        test_acc = accuracy(y_test, model.predict(X_test))
        results[init] = {'train_acc': train_acc, 'test_acc': test_acc, 'losses': (model.train_losses, model.val_losses)}
        plt.plot(model.train_losses, label=f"train {init}")
        plt.plot(model.val_losses, '--', label=f"val {init}")

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Weight initialization comparison')
    plt.legend()
    plt.grid(True)
    save_current_fig('weight_initialization_comparison')

    print("\n Accuracy table for initializations ")
    print(f"{'init':<15} {'Train acc':<12} {'Test acc':<12}")
    for init, res in results.items():
        print(f"{init:<15} {res['train_acc']:.4f}       {res['test_acc']:.4f}")

    return results
