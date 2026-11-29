import os
import itertools
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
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

def build_tfidf_sequences(
    texts, tokenizer, max_len=30, max_features=1500, vectorizer=None
):
  texts = np.asarray(texts, dtype=str)

  if vectorizer is None:
    vectorizer = TfidfVectorizer(max_features=max_features, lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(texts).toarray().astype(np.float32)
  else:
    tfidf_matrix = vectorizer.transform(texts).toarray().astype(np.float32)

  n_features = tfidf_matrix.shape[1]
  seqs = pad_sequences(
      tokenizer.texts_to_sequences(texts),
      maxlen=max_len,
      padding="post",
      truncating="post",
  )

  feature_names = vectorizer.get_feature_names_out()
  word_to_col = {word: idx for idx, word in enumerate(feature_names)}
  idx_to_word = {
      idx: word
      for word, idx in tokenizer.word_index.items()
      if tokenizer.num_words is None or idx < tokenizer.num_words
  }

  sequences_3d = np.zeros((len(texts), max_len, n_features), dtype=np.float32)
  for i, row_seq in enumerate(seqs):
    for t, token_id in enumerate(row_seq):
      word = idx_to_word.get(token_id)
      if word and word in word_to_col:
        col_idx = word_to_col[word]
        sequences_3d[i, t, col_idx] = tfidf_matrix[i, col_idx]

  return sequences_3d, vectorizer


def tune_vanilla_rnn_tfidf(
    build_fn,
    X_train,
    y_train,
    vocab_size,
    embedding_dim=64,
    max_len=30,
    param_grid=None,
    cv=3,
    epochs=15,
    seed=42,
    save_csv_path=None,
):
  if param_grid is None:
    param_grid = {
        "hidden_units": [32, 64],
        "dropout_rate": [0.2, 0.3],
        "lr": [1e-3, 5e-4],
        "batch_size": [16, 32],
    }

  y_train_arr = np.asarray(y_train)
  keys = list(param_grid.keys())
  combos = list(itertools.product(*[param_grid[k] for k in keys]))
  skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)

  records = []
  best_score = -1.0
  best_params = None

  for vals in combos:
    cfg = dict(zip(keys, vals))
    fold_scores = []

    for tr_idx, va_idx in skf.split(X_train, y_train_arr):
      tf.keras.backend.clear_session()
      tf.random.set_seed(seed)

      model = build_fn(
          vocab_size=vocab_size,
          embedding_dim=embedding_dim,
          max_len=max_len,
          hidden_units=cfg["hidden_units"],
          dropout_rate=cfg["dropout_rate"],
          lr=cfg["lr"],
          use_tfidf=True,
      )
      model.fit(
          X_train[tr_idx],
          y_train_arr[tr_idx],
          epochs=epochs,
          batch_size=cfg["batch_size"],
          verbose=0,
      )
      y_prob = model.predict(X_train[va_idx], verbose=0).ravel()
      y_pred = (y_prob >= 0.5).astype(int)
      fold_scores.append(
          f1_score(y_train_arr[va_idx], y_pred, zero_division=0)
      )

    mean_score = float(np.mean(fold_scores))
    records.append({
        **cfg,
        "mean_f1": round(mean_score, 4),
        "std_f1": round(float(np.std(fold_scores)), 4),
    })

    if mean_score > best_score:
      best_score = mean_score
      best_params = cfg

  cv_df = pd.DataFrame(records).sort_values(by="mean_f1", ascending=False)
  if save_csv_path:
    os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)
    cv_df.to_csv(save_csv_path, index=False)

  return best_params, best_score, cv_df