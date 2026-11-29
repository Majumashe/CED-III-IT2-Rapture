import time

from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau


def train_model(model, X_tr, y_tr, X_val, y_val, epochs=20, batch_size=32, early_stopping_patience=4, reduce_lr_patience=2, verbose=0):
    """
    Entrena un modelo Keras ya compilado, usando EarlyStopping y
    ReduceLROnPlateau, y mide el tiempo de entrenamiento.

    Retorna:
    history : tf.keras.callbacks.History
        Historial de entrenamiento (incluye loss/accuracy por época).
    train_time : float
        Tiempo de entrenamiento en segundos (redondeado a 2 decimales).
    """
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=early_stopping_patience, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=reduce_lr_patience, min_lr=1e-5)
    ]

    t0 = time.time()
    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=verbose
    )
    train_time = round(time.time() - t0, 2)

    return history, train_time