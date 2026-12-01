"""Task 2 models (hourly update of proposal 4.3): PM2.5 at t+1 .. t+5 h from the last 24 h.

Encoder–decoder (chapter 8) with GRU cells, optionally with additive (Bahdanau) attention:
  encoder  GRU over the window → states h_1..h_L, last state h_L
  decoder  GRUCell, 5 steps, state starts at h_L. Input at step k: previous PM2.5 + the 6 calendar
           features of target hour k (+ attention context c_k). Output: Dense(Dropout([s_k, c_k])).
  attention e_ki = vᵀ tanh(W h_i + U s_{k-1}),  α_k = softmax(e_k),  c_k = Σ_i α_ki h_i
  change="origin"    adds PM2.5(t) to every output: the network learns the change since t (the group's
                     Task 1 trick). In E4 this collapsed at far steps (val NSE 0.70 → 0.15 at t+5, 29/11)
  change="previous"  adds the previous decoder input (true value in training, own output otherwise):
                     each step learns one hour of change

Teacher forcing: in training the previous PM2.5 fed to step k is the true value; with training=False
(validation loss, prediction) it is the model's own previous output. Keras computes val_loss with
training=False, so early stopping watches the free-running error.
Scheduled sampling (sampling=True, E5, Bengio et al. 2015): in training each step instead receives the model's
own previous output (gradient stopped) with probability p, which SamplingSchedule raises from 0 to 1.

    inputs = task2_inputs(ds["train"])                       # dict, see below
    build = build_seq2seq(units=64, attention=True)          # zero-argument builder for train.fit
    alpha = attention_weights(model, task2_inputs(w))       # (N, 5, L)
"""

import keras
import numpy as np
from keras import layers, ops

from data import Windows


def task2_inputs(w: Windows) -> dict:
    """Model inputs for one split. `y_teacher` (true targets) is read only when training=True."""
    return {"X": w.X, "time_future": w.time_future, "pm_now": w.pm_now[:, None].astype(np.float32),
            "y_teacher": w.y.astype(np.float32)}


class Seq2Seq(keras.Model):
    def __init__(self, units: int = 64, horizons: int = 5, attention: bool = True, change: str | None = None,
                 dropout: float = 0.2, sampling: bool = False, **kw):
        super().__init__(**kw)
        assert change in (None, "origin", "previous")
        self.horizons, self.use_attention, self.change, self.sampling = horizons, attention, change, sampling
        if sampling:  # probability of feeding the own output in training, set by SamplingSchedule
            self.ss_p = keras.Variable(0.0, trainable=False, name="ss_p")
            self.ss_seed = keras.random.SeedGenerator(0)
        self.encoder = layers.GRU(units, return_sequences=True, return_state=True, name="encoder")
        self.decoder = layers.GRUCell(units, name="decoder")
        if attention:  # bias-free projections, as in models_task1.build_attention
            self.W = layers.Dense(units, use_bias=False, name="W")
            self.U = layers.Dense(units, use_bias=False, name="U")
            self.v = layers.Dense(1, use_bias=False, name="v")
        self.drop = layers.Dropout(dropout)
        self.out = layers.Dense(1, name="out")

    def call(self, inputs, training=False, return_attention=False):
        H, s = self.encoder(inputs["X"])                       # (N, L, u), (N, u)
        keys = self.W(H) if self.use_attention else None
        prev = inputs["pm_now"]                                # (N, 1)
        outputs, alphas = [], []
        for k in range(self.horizons):
            x = [prev, inputs["time_future"][:, k, :]]
            if self.use_attention:
                e = self.v(ops.tanh(keys + ops.expand_dims(self.U(s), 1)))  # (N, L, 1)
                a = ops.softmax(e, axis=1)
                c = ops.sum(a * H, axis=1)                                 # (N, u)
                x.append(c)
                alphas.append(a[..., 0])
            s, _ = self.decoder(ops.concatenate(x, axis=-1), s, training=training)
            z = ops.concatenate([s, c], axis=-1) if self.use_attention else s
            y_k = self.out(self.drop(z, training=training))
            if self.change == "origin":
                y_k = y_k + inputs["pm_now"]
            elif self.change == "previous":
                y_k = y_k + prev
            outputs.append(y_k)
            if not training:
                prev = y_k
            elif self.sampling:  # scheduled sampling: own output (no gradient) with probability ss_p
                own = keras.random.uniform(ops.shape(y_k), seed=self.ss_seed) < self.ss_p
                prev = ops.where(own, ops.stop_gradient(y_k), inputs["y_teacher"][:, k:k + 1])
            else:
                prev = inputs["y_teacher"][:, k:k + 1]   # teacher forcing only in training
        y = ops.concatenate(outputs, axis=-1)                  # (N, H)
        return (y, ops.stack(alphas, axis=1)) if return_attention else y


CHANGE_SUFFIX = {None: "", "origin": "_change", "previous": "_step"}


class SamplingSchedule(keras.callbacks.Callback):
    """Scheduled sampling curriculum: p(own output) rises linearly from 0 (epoch 0) to 1 at epoch `ramp`."""

    def __init__(self, ramp: int = 20):
        super().__init__()
        self.ramp = ramp

    def on_epoch_begin(self, epoch, logs=None):
        self.model.ss_p.assign(min(1.0, epoch / self.ramp))


def build_seq2seq(units: int = 64, attention: bool = True, change: str | None = None, horizons: int = 5,
                  dropout: float = 0.2, sampling: bool = False):
    """Zero-argument builder (train.fit expects one). Names: s2s_gru[_att][_change|_step][_ss]."""
    name = "s2s_gru" + ("_att" if attention else "") + CHANGE_SUFFIX[change] + ("_ss" if sampling else "")
    return lambda: Seq2Seq(units, horizons, attention, change, dropout, sampling, name=name)


def attention_weights(model: Seq2Seq, inputs: dict, batch: int = 1024) -> np.ndarray:
    """α for every window and decoder step, shape (N, H, L); rows sum to 1."""
    n = len(inputs["X"])
    parts = [model({k: v[i:i + batch] for k, v in inputs.items()}, training=False, return_attention=True)[1]
             for i in range(0, n, batch)]
    return np.concatenate([np.asarray(p) for p in parts])


if __name__ == "__main__":
    # self-check on random data: shapes, α sums to 1, and prediction never reads y_teacher
    rng = np.random.default_rng(0)
    N, L, F = 8, 24, 5
    inp = {"X": rng.normal(size=(N, L, F)).astype("float32"),
           "time_future": rng.normal(size=(N, 5, 6)).astype("float32"),
           "pm_now": rng.normal(size=(N, 1)).astype("float32"), "y_teacher": rng.normal(size=(N, 5)).astype("float32")}
    for att, change, ss in [(False, None, False), (True, None, False), (True, "origin", False),
                            (True, "previous", False), (True, None, True)]:
        m = build_seq2seq(16, att, change, sampling=ss)()
        y = np.asarray(m(inp, training=False))
        assert y.shape == (N, 5)
        other = {**inp, "y_teacher": np.zeros_like(inp["y_teacher"])}
        assert np.allclose(y, np.asarray(m(other, training=False))), "prediction depends on y_teacher"
        if att:
            a = attention_weights(m, inp)
            assert a.shape == (N, 5, L) and np.allclose(a.sum(-1), 1, atol=1e-5)
        print(m.name, "ok", m.count_params(), "params")
