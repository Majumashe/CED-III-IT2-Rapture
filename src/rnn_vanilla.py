import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout, SpatialDropout1D


def build_vanilla_rnn(
    vocab_size,
    embedding_dim=64,
    max_len=32,
    hidden_units=64,
    dropout_rate=0.3,
    lr=1e-3,
    n_classes=28,
):
    model = Sequential(
        [
            Embedding(input_dim=vocab_size, output_dim=embedding_dim),
            SpatialDropout1D(0.2),
            SimpleRNN(hidden_units, dropout=dropout_rate),
            Dense(32, activation="relu"),
            Dropout(dropout_rate),
            Dense(1, activation="sigmoid") if n_classes <= 2 else Dense(n_classes, activation="softmax"),
        ],
        name="Vanilla_RNN",
    )

    loss_fn = "binary_crossentropy" if n_classes <= 2 else "sparse_categorical_crossentropy"
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model