import numpy as np
import matplotlib.pyplot as plt
from data_utils import load_and_prepare_data, generate_linear, generate_xor, generate_circle
from perceptron import Perceptron
from visualization import (plot_loss_curves, plot_decision_boundary,
                           plot_misclassified, plot_roc_curve, save_current_fig)
from metrics import accuracy, precision, recall, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

def synthetic_data_experiment():
    """Демонстрация работы перцептрона на разных типах данных"""
    print("\n--- Task 1: Synthetic data experiments ---")

    # Линейно разделимые данные
    X_lin, y_lin = generate_linear(n=300, noise=0.1)
    # Нормализация
    mean, std = X_lin.mean(axis=0), X_lin.std(axis=0)
    X_lin_norm = (X_lin - mean) / (std + 1e-8)
    model_lin = Perceptron()
    model_lin.fit(X_lin_norm, y_lin, X_lin_norm, y_lin, epochs=100, lr=0.1, batch_size=32, verbose=False)
    acc_lin = accuracy(y_lin, model_lin.predict(X_lin_norm))
    print(f"Linear separable data accuracy: {acc_lin:.4f}")
    plot_decision_boundary(model_lin, X_lin_norm, y_lin, title="Linear data (success)")

    # XOR данные (нелинейно разделимые)
    X_xor, y_xor = generate_xor(n=300, noise=0.05)
    mean_xor, std_xor = X_xor.mean(axis=0), X_xor.std(axis=0)
    X_xor_norm = (X_xor - mean_xor) / (std_xor + 1e-8)
    model_xor = Perceptron()
    model_xor.fit(X_xor_norm, y_xor, X_xor_norm, y_xor, epochs=100, lr=0.1, batch_size=32, verbose=False)
    acc_xor = accuracy(y_xor, model_xor.predict(X_xor_norm))
    print(f"XOR data accuracy: {acc_xor:.4f} (should be ~0.5, chance level)")
    plot_decision_boundary(model_xor, X_xor_norm, y_xor, title="XOR data (failure)")

    # Круг (нелинейно разделимый)
    X_circ, y_circ = generate_circle(n=300, radius=1.0, noise=0.05)
    mean_circ, std_circ = X_circ.mean(axis=0), X_circ.std(axis=0)
    X_circ_norm = (X_circ - mean_circ) / (std_circ + 1e-8)
    model_circ = Perceptron()
    model_circ.fit(X_circ_norm, y_circ, X_circ_norm, y_circ, epochs=100, lr=0.1, batch_size=32, verbose=False)
    acc_circ = accuracy(y_circ, model_circ.predict(X_circ_norm))
    print(f"Circle data accuracy: {acc_circ:.4f} (should be ~0.5)")
    plot_decision_boundary(model_circ, X_circ_norm, y_circ, title="Circle data (failure)")

def hinge_vs_crossentropy():
    """Сравнение Hinge loss и кросс-энтропии"""
    X_train, X_test, y_train, y_test = load_and_prepare_data()

    model_ce = Perceptron(loss_type='cross_entropy')
    model_hinge = Perceptron(loss_type='hinge')

    print("Training with cross-entropy...")
    model_ce.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batch_size=32, verbose=False)
    print("Training with hinge loss...")
    model_hinge.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batch_size=32, verbose=False)

    # Графики loss
    plt.figure()
    plt.plot(model_ce.train_losses, label='Cross-entropy train')
    plt.plot(model_ce.val_losses, '--', label='Cross-entropy val')
    plt.plot(model_hinge.train_losses, label='Hinge train')
    plt.plot(model_hinge.val_losses, '--', label='Hinge val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss comparison: Cross-entropy vs Hinge')
    plt.legend()
    plt.grid(True)
    save_current_fig('hinge_vs_crossentropy')

    acc_ce_train = accuracy(y_train, model_ce.predict(X_train))
    acc_ce_test = accuracy(y_test, model_ce.predict(X_test))
    acc_hinge_train = accuracy(y_train, model_hinge.predict(X_train))
    acc_hinge_test = accuracy(y_test, model_hinge.predict(X_test))

    print("\n=== Comparison ===")
    print(f"Cross-entropy: train acc={acc_ce_train:.4f}, test acc={acc_ce_test:.4f}")
    print(f"Hinge:         train acc={acc_hinge_train:.4f}, test acc={acc_hinge_test:.4f}")


def l2_regularization_experiment():
    """Влияние L2-регуляризации (lambda_reg)"""
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    lambdas = [0, 0.001, 0.01, 0.1]
    results = {}

    plt.figure(figsize=(12, 8))
    for lam in lambdas:
        print(f"Training with lambda_reg={lam}")
        model = Perceptron(loss_type='cross_entropy', lambda_reg=lam)
        model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batch_size=32, verbose=False)
        train_acc = accuracy(y_train, model.predict(X_train))
        test_acc = accuracy(y_test, model.predict(X_test))
        results[lam] = {'train_acc': train_acc, 'test_acc': test_acc, 'w_norm': np.linalg.norm(model.w)}
        plt.plot(model.train_losses, label=f"train λ={lam}")
        plt.plot(model.val_losses, '--', label=f"val λ={lam}")

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('L2 regularization effect on loss')
    plt.legend()
    plt.grid(True)
    save_current_fig('l2_regularization_effect')

    print("\n=== L2 regularization results ===")
    print(f"{'lambda':<10} {'Train acc':<12} {'Test acc':<12} {'||w||':<12}")
    for lam, res in results.items():
        print(f"{lam:<10} {res['train_acc']:.4f}       {res['test_acc']:.4f}       {res['w_norm']:.4f}")

def metrics_and_error_analysis():
    """Вычисление precision, recall, F1, ROC-AUC, ROC-кривая, визуализация ошибок"""
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    model = Perceptron()
    model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batch_size=32, verbose=False)

    y_pred = model.predict(X_test)
    y_scores = model.forward(X_test)  # вероятности

    acc = accuracy(y_test, y_pred)
    prec = precision(y_test, y_pred)
    rec = recall(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_scores)

    print("\n=== Metrics on test set ===")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    # ROC-кривая
    plot_roc_curve(y_test, y_scores)
    # Визуализация ошибочных точек
    plot_misclassified(model, X_test, y_test, title="Misclassified points on test set")

def momentum_experiment():
    """Сравнение SGD с моментом (beta = 0, 0.5, 0.9, 0.99)"""
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    betas = [0, 0.5, 0.9, 0.99]
    results = {}

    plt.figure(figsize=(12, 8))
    for beta in betas:
        print(f"Training with momentum beta={beta}")
        model = Perceptron()
        model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=0.1, batch_size=32, momentum=beta, verbose=False)
        train_acc = accuracy(y_train, model.predict(X_train))
        test_acc = accuracy(y_test, model.predict(X_test))
        results[beta] = {'train_acc': train_acc, 'test_acc': test_acc}
        plt.plot(model.train_losses, label=f"train β={beta}")
        plt.plot(model.val_losses, '--', label=f"val β={beta}")

    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Momentum comparison')
    plt.legend()
    plt.grid(True)
    save_current_fig('momentum_comparison')

    print("\n=== Momentum results ===")
    print(f"{'beta':<6} {'Train acc':<12} {'Test acc':<12}")
    for beta, res in results.items():
        print(f"{beta:<6} {res['train_acc']:.4f}       {res['test_acc']:.4f}")

def cross_validation_hyperparams():
    """5-fold CV для выбора learning rate и batch size, затем финальное обучение"""
    X_train, X_test, y_train, y_test = load_and_prepare_data()

    # Параметры для перебора
    lr_candidates = [0.01, 0.1, 0.5]
    batch_candidates = [16, 32, 64]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_score = -np.inf
    best_params = None
    results = []

    for lr in lr_candidates:
        for bs in batch_candidates:
            fold_scores = []
            for train_idx, val_idx in skf.split(X_train, y_train):
                X_tr, X_val = X_train[train_idx], X_train[val_idx]
                y_tr, y_val = y_train[train_idx], y_train[val_idx]

                model = Perceptron()
                model.fit(X_tr, y_tr, X_val, y_val, epochs=50, lr=lr, batch_size=bs, verbose=False)
                val_acc = accuracy(y_val, model.predict(X_val))
                fold_scores.append(val_acc)

            mean_acc = np.mean(fold_scores)
            std_acc = np.std(fold_scores)
            results.append((lr, bs, mean_acc, std_acc))
            print(f"LR={lr}, BS={bs} -> CV accuracy: {mean_acc:.4f} ± {std_acc:.4f}")

            if mean_acc > best_score:
                best_score = mean_acc
                best_params = (lr, bs)

    print(f"\nBest hyperparameters: lr={best_params[0]}, batch_size={best_params[1]} with CV accuracy={best_score:.4f}")

    # Финальное обучение на всех обучающих данных
    final_model = Perceptron()
    final_model.fit(X_train, y_train, X_test, y_test, epochs=100, lr=best_params[0], batch_size=best_params[1],
                    verbose=True)
    final_test_acc = accuracy(y_test, final_model.predict(X_test))
    print(f"Final test accuracy with best params: {final_test_acc:.4f}")

    return best_params, final_test_acc
