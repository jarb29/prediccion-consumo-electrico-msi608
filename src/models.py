"""Arquitecturas de redes neuronales evaluadas en el proyecto.

Todos los modelos comparten la misma interfaz —dos entradas (secuencia +
identidad de subestación vía `Embedding`) y una salida `Dense(HORIZON)`— de
modo que la comparación es justa y las diferencias observadas se deben
exclusivamente a la arquitectura interna.
"""

import tensorflow as tf

from .config import EMB_DIM, HORIZON, LOOKBACK, SEQ_FEATS


def _inputs(n_subs: int, lookback: int = LOOKBACK, n_feats: int = len(SEQ_FEATS)):
    seq = tf.keras.Input((lookback, n_feats), name="seq")
    sid = tf.keras.Input((), dtype="int32", name="sub")
    emb = tf.keras.layers.Flatten()(tf.keras.layers.Embedding(n_subs, EMB_DIM)(sid))
    return seq, sid, emb


def _head(x, emb, horizon: int = HORIZON):
    """Cabeza común: concatena el embedding de subestación y proyecta al horizonte."""
    x = tf.keras.layers.Concatenate()([x, emb])
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    return tf.keras.layers.Dense(horizon)(x)


def build_mlp(n_subs: int):
    seq, sid, emb = _inputs(n_subs)
    x = tf.keras.layers.Flatten()(seq)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    return tf.keras.Model([seq, sid], _head(x, emb), name="MLP")


def build_cnn(n_subs: int):
    seq, sid, emb = _inputs(n_subs)
    x = tf.keras.layers.Conv1D(64, 3, activation="relu", padding="causal")(seq)
    x = tf.keras.layers.Conv1D(64, 3, activation="relu", padding="causal")(x)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.Conv1D(32, 3, activation="relu", padding="causal")(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    return tf.keras.Model([seq, sid], _head(x, emb), name="CNN1D")


def build_lstm(n_subs: int):
    seq, sid, emb = _inputs(n_subs)
    x = tf.keras.layers.LSTM(64)(seq)
    return tf.keras.Model([seq, sid], _head(x, emb), name="LSTM")


def build_gru(n_subs: int):
    seq, sid, emb = _inputs(n_subs)
    x = tf.keras.layers.GRU(64)(seq)
    return tf.keras.Model([seq, sid], _head(x, emb), name="GRU")


def build_cnn_lstm(n_subs: int):
    seq, sid, emb = _inputs(n_subs)
    x = tf.keras.layers.Conv1D(64, 3, activation="relu", padding="causal")(seq)
    x = tf.keras.layers.MaxPooling1D(2)(x)
    x = tf.keras.layers.LSTM(64)(x)
    return tf.keras.Model([seq, sid], _head(x, emb), name="CNN-LSTM")


def build_bilstm(n_subs: int):
    """LSTM bidireccional apilada: mayor capacidad para dependencias en ambos sentidos."""
    seq, sid, emb = _inputs(n_subs)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(64, return_sequences=True))(seq)
    x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(48))(x)
    return tf.keras.Model([seq, sid], _head(x, emb), name="BiLSTM")


@tf.keras.utils.register_keras_serializable()
class PositionalEmbedding(tf.keras.layers.Layer):
    """Codificación posicional aprendida: la atención no tiene noción de orden por sí sola."""

    def __init__(self, seq_len, d_model, **kwargs):
        super().__init__(**kwargs)
        self.seq_len, self.d_model = seq_len, d_model
        self.pos = tf.keras.layers.Embedding(seq_len, d_model)

    def build(self, input_shape):
        self.pos.build((self.seq_len,))
        super().build(input_shape)

    def call(self, x):
        return x + self.pos(tf.range(self.seq_len))

    def get_config(self):
        c = super().get_config()
        c.update(seq_len=self.seq_len, d_model=self.d_model)
        return c


def transformer_block(x, d_model, num_heads, ff_dim, dropout=0.1):
    """Bloque codificador: auto-atención multi-cabeza + feed-forward, con conexiones residuales."""
    attn = tf.keras.layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=d_model // num_heads, dropout=dropout)(x, x)
    x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(tf.keras.layers.Add()([x, attn]))
    ff = tf.keras.layers.Dense(ff_dim, activation="relu")(x)
    ff = tf.keras.layers.Dropout(dropout)(ff)
    ff = tf.keras.layers.Dense(d_model)(ff)
    return tf.keras.layers.LayerNormalization(epsilon=1e-6)(tf.keras.layers.Add()([x, ff]))


def build_transformer(n_subs: int, d_model=64, n_heads=4, n_blocks=2, ff=128, dropout=0.1):
    """Codificador Transformer: el mismo mecanismo de auto-atención de los LLM,
    aplicado aquí a series temporales."""
    seq, sid, emb = _inputs(n_subs)
    x = tf.keras.layers.Dense(d_model)(seq)
    x = PositionalEmbedding(LOOKBACK, d_model)(x)
    for _ in range(n_blocks):
        x = transformer_block(x, d_model, n_heads, ff, dropout)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    return tf.keras.Model([seq, sid], _head(x, emb), name="Transformer")


BUILDERS = {
    "MLP": build_mlp,
    "CNN1D": build_cnn,
    "LSTM": build_lstm,
    "GRU": build_gru,
    "CNN-LSTM": build_cnn_lstm,
    "BiLSTM": build_bilstm,
    "Transformer": build_transformer,
}
