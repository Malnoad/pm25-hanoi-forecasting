"""Task 1 models (proposal 3.3): plain recurrent variants and LSTM + additive (Bahdanau) attention.

Every `build_*` returns a zero-argument builder, as expected by train.fit / train.run_seeds:
    build = build_rnn("gru", units=64, layers=1, input_shape=(16, 23))
    model, hist = fit(build, ds, seed=0)
    alpha = attention_weights(model, ds["test"].X)     # (N, 16), LSTM + Attention only
"""

import keras
import numpy as np
from keras import layers

CELLS = {"rnn": layers.SimpleRNN, "gru": layers.GRU, "lstm": layers.LSTM}


def build_rnn(kind: str = "lstm", units: int = 64, n_layers: int = 1, input_shape=(16, 23),
              dropout: float = 0.2, horizons: int = 1):
    """SimpleRNN / GRU / LSTM stack; only the last state h_L goes to the output layer."""
    Cell = CELLS[kind]

    def build() -> keras.Model:
        inp = keras.Input(shape=input_shape)
        h = inp
        for i in range(n_layers):
            h = Cell(units, return_sequences=i < n_layers - 1, name=f"{kind}_{i + 1}")(h)
        out = layers.Dense(horizons, name="out")(layers.Dropout(dropout)(h))
        return keras.Model(inp, out, name=f"{kind}{n_layers}x{units}")
    return build


def build_attention(kind: str = "lstm", units: int = 64, n_layers: int = 1, input_shape=(16, 21),
                    dropout: float = 0.2, horizons: int = 1):
    """LSTM or GRU encoder + additive attention (proposal 3.3; GRU variant added 25/11/2026).

    The top recurrent layer returns all states h_1..h_L (keys/values) and the last state h_L (query).
    Score e_i = vᵀ tanh(W h_i + U h_L) → α = softmax(e) → context c = Σ α_i h_i
    → Dense(Dropout([c, h_L])).
    Keras' AdditiveAttention alone scores vᵀ tanh(h_i + h_L) (only v is learned), so W and U are
    added as bias-free Dense projections of the keys and the query.
    """
    def build() -> keras.Model:
        inp = keras.Input(shape=input_shape)
        h = inp
        Cell = CELLS[kind]
        for i in range(n_layers - 1):
            h = Cell(units, return_sequences=True, name=f"{kind}_{i + 1}")(h)
        H, h_last, *_ = Cell(units, return_sequences=True, return_state=True, name=f"{kind}_{n_layers}")(h)
        keys = layers.Dense(units, use_bias=False, name="W")(H)                                    # W h_i
        query = layers.Dense(units, use_bias=False, name="U")(layers.Reshape((1, units))(h_last))  # U h_L
        context, scores = layers.AdditiveAttention(name="attention")([query, H, keys],             # value = h_i
                                                                     return_attention_scores=True)
        z = layers.Concatenate()([layers.Flatten()(context), h_last])
        out = layers.Dense(horizons, name="out")(layers.Dropout(dropout)(z))
        return keras.Model(inp, out, name=f"{kind}_att{n_layers}x{units}")
    return build


def build_lstm_attention(units: int = 64, n_layers: int = 1, input_shape=(16, 21), dropout: float = 0.2,
                         horizons: int = 1):
    """The proposal's main model: LSTM + additive attention."""
    return build_attention("lstm", units, n_layers, input_shape, dropout, horizons)


def attention_weights(model: keras.Model, X: np.ndarray) -> np.ndarray:
    """α for each window, shape (N, L); each row sums to 1. Only for build_attention models."""
    scores = model.get_layer("attention").output[1]  # (N, 1, L)
    probe = keras.Model(model.inputs, scores)
    return probe.predict(X, batch_size=512, verbose=0)[:, 0, :]


VARIANTS = {
    # name → builder factory taking (units, input_shape); proposal 3.3's five models + GRU+Att
    "rnn": lambda u, s: build_rnn("rnn", u, 1, s),
    "gru": lambda u, s: build_rnn("gru", u, 1, s),
    "lstm": lambda u, s: build_rnn("lstm", u, 1, s),
    "lstm_2layer": lambda u, s: build_rnn("lstm", u, 2, s),
    "lstm_attention": lambda u, s: build_attention("lstm", u, 1, s),
    "gru_attention": lambda u, s: build_attention("gru", u, 1, s),
}
ATTENTION_MODELS = ("lstm_attention", "gru_attention")
