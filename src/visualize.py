import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


def plot_learning_curves(histories, save_path=None):

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for name, hist in histories.items():
        hist_dict = hist.history if hasattr(hist, 'history') else hist
        axes[0].plot(hist_dict['val_loss'], label=f'{name} (val)')
        axes[1].plot(hist_dict['val_accuracy'], label=f'{name} (val)')

    axes[0].set_title('Pérdida de Validación por Modelo')
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel('Binary Crossentropy')
    axes[0].legend()

    axes[1].set_title('Exactitud de Validación por Modelo')
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
    return fig


def plot_confusion_matrices(predictions, y_test, save_path=None):
    n_models = len(predictions)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4))
    if n_models == 1:
        axes = [axes]

    for ax, (name, y_pred) in zip(axes, predictions.items()):
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Negative', 'Positive'])
        disp.plot(ax=ax, cmap='Blues', colorbar=False)
        ax.set_title(name)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
    return fig