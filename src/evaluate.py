from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score,
    classification_report
)


def evaluate_model(model, X_test, y_test, model_name, train_time=None, threshold=0.5, print_report=True):
    """
    Evalúa un modelo binario ya entrenado sobre un conjunto de test,
    calculando las métricas estándar pedidas por el enunciado de la IT2.

    Retorna:
    metrics_row : dict
        Diccionario con Model, Accuracy, Precision, Recall, F1_Score,
        Cohens_Kappa, Params y (si se proveyó) Train_Time_s. Pensado para
        acumularse en una lista y convertirse en un DataFrame de comparación.
    y_pred : np.ndarray
        Predicciones binarias (0/1), útiles para graficar matrices de
        confusión con `visualize.plot_confusion_matrices`.
    """
    y_prob = model.predict(X_test, verbose=0).ravel()
    y_pred = (y_prob >= threshold).astype(int)

    metrics_row = {
        'Model': model_name,
        'Accuracy': round(float(accuracy_score(y_test, y_pred)), 4),
        'Precision': round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        'Recall': round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        'F1_Score': round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        'Cohens_Kappa': round(float(cohen_kappa_score(y_test, y_pred)), 4),
        'Params': int(model.count_params()),
    }
    if train_time is not None:
        metrics_row['Train_Time_s'] = train_time

    if print_report:
        print(f'=== {model_name} ===')
        print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    return metrics_row, y_pred