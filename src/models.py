import tensorflow as tf
from tensorflow.keras import Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout, SpatialDropout1D, LSTM


def build_dense_tfidf(input_dim, hidden_units=32, dropout_rate=0.3, lr=1e-3, seed=None):
    """
    Red densa (DNN) para vectores TF-IDF.

    input_dim : tamaño del vocabulario TF-IDF (numero de columnas de X).
    hidden_units : neuronas de la capa oculta (32 fue la mejor en el ajuste).
    seed : si se pasa, fija la semilla para que los resultados sean reproducibles.
    """
    if seed is not None:
        tf.keras.utils.set_random_seed(seed)
    model = Sequential([
        Input(shape=(input_dim,)),                 # vector TF-IDF de cada comentario
        Dense(hidden_units, activation='relu'),    # capa oculta
        Dropout(dropout_rate),                     # apaga neuronas al azar contra el sobreajuste
        Dense(1, activation='sigmoid')             # probabilidad de positivo
    ], name='Dense_TFIDF')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def build_rnn_model(vocab_size, embedding_dim=64, max_len=30, rnn_units=64, dropout_rate=0.3, lr=1e-3):
    model = Sequential([
        Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=max_len),
        SpatialDropout1D(0.2),
        SimpleRNN(rnn_units, dropout=dropout_rate),
        Dense(32, activation='relu'),
        Dropout(dropout_rate),
        Dense(1, activation='sigmoid'),
    ], name='RNN_Model')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='binary_crossentropy',
        metrics=['accuracy'],
    )
    return model

def build_lstm_model(vocab_size, embedding_dim=64, max_len=30, hidden_units=64,dropout_rate=0.3, lr=1e-3):
    
    model = Sequential([
        Input(shape=(max_len,)),
        Embedding(input_dim=vocab_size, output_dim=embedding_dim),
        SpatialDropout1D(0.2),
        LSTM(hidden_units, dropout=dropout_rate, recurrent_dropout=0.2),
        Dense(32, activation='relu'),
        Dropout(dropout_rate),
        Dense(1, activation='sigmoid')
    ], name='LSTM')
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),  # evita que el LSTM colapse (ver seccion 5 del notebook 03)
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

def build_vanilla_rnn(vocab_size, embedding_dim=64, max_len=30, hidden_units=64, dropout_rate=0.3, lr=5e-4, n_classes=2, use_tfidf=True):
  output_layer = (
      Dense(1, activation="sigmoid")
      if n_classes <= 2
      else Dense(n_classes, activation="softmax")
  )
  loss_fn = (
      "binary_crossentropy"
      if n_classes <= 2
      else "sparse_categorical_crossentropy"
  )

  if use_tfidf:
    model = Sequential(
        [
            Input(shape=(max_len, vocab_size)),
            SpatialDropout1D(0.2),
            SimpleRNN(hidden_units, dropout=dropout_rate),
            Dense(32, activation="relu"),
            Dropout(dropout_rate),
            output_layer,
        ],
        name="Vanilla_RNN_TFIDF",
    )
  else:
    model = Sequential(
        [
            Input(shape=(max_len,)),
            Embedding(input_dim=vocab_size, output_dim=embedding_dim),
            SpatialDropout1D(0.2),
            SimpleRNN(hidden_units, dropout=dropout_rate),
            Dense(32, activation="relu"),
            Dropout(dropout_rate),
            output_layer,
        ],
        name="Vanilla_RNN",
    )

  model.compile(
      optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
      loss=loss_fn,
      metrics=["accuracy"],
  )
  return model
