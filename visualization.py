import matplotlib.pyplot as plt
import numpy as np
import os
import glob
from datetime import datetime
import re

# Папка для сохранённых изображений
FIG_DIR = os.path.join(os.getcwd(), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
OVERWRITE_FIGURES = True


def _sanitize_filename(s: str) -> str:
    s = s or "figure"
    s = re.sub(r"[^0-9a-zA-Z-_]+", "_", s)
    s = s.strip("_")
    if not s:
        s = "figure"
    return s


def save_current_fig(title: str = None, prefix: str = "fig") -> str:
    """Сохранить текущую matplotlib-фигуру в папку figures и вернуть путь файла."""
    name = _sanitize_filename(title) if title else prefix
    if OVERWRITE_FIGURES:
        # удалить все предыдущие варианты
        pattern = os.path.join(FIG_DIR, f"{name}*.png")
        for p in glob.glob(pattern):
            try:
                os.remove(p)
            except Exception:
                pass
        fname = f"{name}.png"
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        fname = f"{name}_{ts}.png"
    path = os.path.join(FIG_DIR, fname)
    try:
        plt.tight_layout()
    except Exception:
        pass
    plt.savefig(path)
    plt.close()
    return path


def clean_old_timestamped_figures(dry_run: bool = False) -> list:
    """Удалить (или показать в dry_run) файлы с временными метками в имени из папки figures.

    Удаляются файлы, которые соответствуют шаблону: name_YYYYMMDD_HHMMSS_<micro>.png
    Возвращает список путей, которые были удалены (или были бы удалены при dry_run=False).
    """
    removed = []
    pattern = re.compile(r".*_[0-9]{8}_[0-9]{6}_[0-9]+\.png$")
    for fname in os.listdir(FIG_DIR):
        if pattern.match(fname):
            path = os.path.join(FIG_DIR, fname)
            removed.append(path)
            if not dry_run:
                try:
                    os.remove(path)
                except Exception:
                    pass
    return removed

def plot_loss_curves(train_losses, val_losses, title="Loss over epochs"):   # уменьшение/увеличение ошибки
    plt.figure(figsize=(8,5))
    plt.plot(train_losses, label='Train loss')
    plt.plot(val_losses, label='Validation loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    save_current_fig(title or "loss_curve")

def plot_decision_boundary(model, X, y, title="Decision boundary"):         # создание сетки точек на области
    x_min, x_max = X[:,0].min(), X[:,0].max()
    y_min, y_max = X[:,1].min(), X[:,1].max()
    # относительный padding 
    span_x = x_max - x_min
    span_y = y_max - y_min
    pad_x = max(0.5, 0.2 * span_x) if span_x > 0 else 0.5
    pad_y = max(0.5, 0.2 * span_y) if span_y > 0 else 0.5
    x_min_pad, x_max_pad = x_min - pad_x, x_max + pad_x
    y_min_pad, y_max_pad = y_min - pad_y, y_max + pad_y
    xx, yy = np.meshgrid(np.linspace(x_min_pad, x_max_pad, 400),
                         np.linspace(y_min_pad, y_max_pad, 400))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap='coolwarm')
    plt.scatter(X[:,0], X[:,1], c=y, cmap='coolwarm', edgecolors='k')
    # прямая w^T x + b = 0
    if model.w is not None:
        w0, w1 = model.w
        x_boundary = np.linspace(x_min, x_max, 100)
        y_boundary = -(w0 * x_boundary + model.b) / w1
        plt.plot(x_boundary, y_boundary, 'k--', label='Decision boundary')
    # установить пределы осей, чтобы сетка покрывала видимую область
    plt.xlim(x_min_pad, x_max_pad)
    plt.ylim(y_min_pad, y_max_pad)
    plt.title(title)
    plt.legend()
    save_current_fig(title or "decision_boundary")

def plot_misclassified(model, X, y_true, title="Misclassified points"):     # сравнивнение предсказанных меток с истинными
    y_pred = model.predict(X)
    mis_idx = np.where(y_pred != y_true)[0]
    plt.scatter(X[:,0], X[:,1], c=y_true, cmap='coolwarm', alpha=0.5)
    plt.scatter(X[mis_idx,0], X[mis_idx,1], facecolors='none', edgecolors='red', s=100, label='misclassified')
    plt.title(title)
    plt.legend()
    save_current_fig(title or "misclassified_points")

def plot_roc_curve(y_true, y_scores):       # вычисление ROC-кривой
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0,1],[0,1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    save_current_fig('roc_curve')
