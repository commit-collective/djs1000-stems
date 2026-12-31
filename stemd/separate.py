# SPDX-License-Identifier: MIT OR Apache-2.0
"""Separating a sample into stems. A separator takes samples (frames, channels) at a rate and gives back each stem's
samples with the same shape: {name: samples}, in protocol.NAMES order. A separator may be given on_progress, called
with the part done so far (0 to 1) while it works.

`Fake` uses no model: its stems are bands of the sample (one-pole filters) that add up to it, for trying the unit
and the network without a GPU. The others run a model: `Demucs` is Meta's Demucs and `StemFission` its Stem Fission,
both pinned in pyproject.toml. They give 4 stems, or 2 as Demucs's own --two-stems does: vocals, and the rest added
together. `separator_for` picks the one that runs a model's name.
"""
import threading
from contextlib import contextmanager

import numpy as np

from .protocol import NAMES


def one_pole(samples, alpha):
    """A one-pole low-pass of each channel."""
    out = np.empty_like(samples)
    state = np.zeros(samples.shape[1], dtype=np.float64)
    for i, frame in enumerate(samples.astype(np.float64)):
        state += alpha * (frame - state)
        out[i] = state
    return out


class Fake:
    name = "fake (filters, no model)"

    def load(self):
        pass

    def __call__(self, samples, rate, count, on_progress=None):
        low = one_pole(samples, 0.02)
        if count == 2:
            return {"vocals": samples - low, "instrumental": low}
        lowest = one_pole(samples, 0.005)
        mid = one_pole(samples, 0.08)
        return {"drums": samples - mid, "bass": lowest, "vocals": mid - low, "other": low - lowest}


def pick_device(wanted="auto"):
    import torch
    if wanted != "auto":
        return wanted
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class Model:
    """What the separators that run a model share. Each one says how its model is loaded (`fetch`) and how a waveform
    is split (`split`)."""
    engine = ""                                              # the name to show
    package = ""                                             # the Python package it runs on
    extra = ""                                               # the extra of pyproject.toml that installs it
    channels = 2                                             # what the model takes

    def __init__(self, model, device="auto"):
        self.model_name, self.wanted = model, device
        self.model, self.device = None, None
        self.lock = threading.Lock()

    @property
    def name(self):
        return "%s %s on %s" % (self.engine, self.model_name, self.device or self.wanted)

    def fetch(self):
        """The model on self.device, its weights downloaded the first time into PyTorch's hub cache."""
        raise NotImplementedError

    def split(self, wav, rate, on_progress):
        """The stems of a tensor (self.channels, frames): {name: tensor of the same shape, on the processor}."""
        raise NotImplementedError

    def load(self):
        with self.lock:
            if self.model is None:
                self.device = pick_device(self.wanted)
                self.model = self.fetch()

    def __call__(self, samples, rate, count, on_progress=None):
        import torch
        self.load()
        frames, channels = samples.shape
        wav = torch.from_numpy(np.ascontiguousarray(samples.T, dtype=np.float32))
        if channels > self.channels:
            wav = wav[:self.channels]
        elif channels < self.channels:
            wav = wav.mean(0, keepdim=True).expand(self.channels, -1)
        parts = {}
        for source, out in self.split(wav, rate, on_progress).items():
            part = out.numpy().T                             # (frames, model channels)
            if not np.isfinite(part).all():
                raise ValueError("the model %s gave a broken %s stem" % (self.model_name, source))
            if channels != part.shape[1]:
                part = np.repeat(part.mean(axis=1, keepdims=True), channels, axis=1)
            parts[source] = fit(part, frames)
        missing = [n for n in NAMES[4] if n not in parts]
        if missing:
            raise ValueError("the model %s has no %s stem" % (self.model_name, ", ".join(missing)))
        if count == 2:
            return {"vocals": parts["vocals"], "instrumental": sum(v for k, v in parts.items() if k != "vocals")}
        return {n: parts[n] for n in NAMES[4]}


class Demucs(Model):
    engine, package, extra = "Demucs", "demucs", "demucs"

    def __init__(self, model="htdemucs", device="auto", shifts=1):
        super().__init__(model, device)
        self.shifts = shifts

    def fetch(self):
        import torch
        from demucs.pretrained import get_model
        # Demucs 4.0.1's checkpoints are whole pickled objects, which PyTorch 2.6 and later refuse by default
        # (torch.load's weights_only). They come from Meta's URL with a checked hash, so they are loaded as before.
        original = torch.load

        def load_all(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original(*args, **kwargs)
        torch.load = load_all
        try:
            model = get_model(self.model_name)
        finally:
            torch.load = original
        model.eval()
        self.channels = model.audio_channels
        return model.to(self.device)

    def split(self, wav, rate, on_progress):
        import torch
        from demucs.apply import apply_model
        import julius
        model = self.model
        if rate != model.samplerate:
            wav = julius.resample_frac(wav, rate, model.samplerate)
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8            # as Demucs's own command does: a silent sample stays silent
        # Each piece of the sample is one call of a model, so apply_model makes its pieces, for each shift and each model
        parts = getattr(model, "models", None) or [model]
        length = wav.shape[-1] + (int(0.5 * model.samplerate) if self.shifts else 0)
        total = 0
        for part in parts:
            stride = int(0.75 * int(model.samplerate * float(part.segment)))
            total += max(1, self.shifts) * max(1, -(-length // max(1, stride)))
        with counting(parts, total, on_progress), torch.no_grad():
            out = apply_model(model, ((wav - mean) / std)[None], device=self.device, shifts=self.shifts,
                              split=True, overlap=0.25, progress=False)[0]
        out = out * std + mean
        if rate != model.samplerate:
            out = julius.resample_frac(out, model.samplerate, rate)
        return dict(zip(model.sources, out.cpu()))


class StemFission(Model):
    engine, package, extra = "Stem Fission", "stem_fission", "stem-fission"
    MODELS = {"stem-fission-small": "v1-Small"}              # stemd's name: Stem Fission's

    def fetch(self):
        import torch
        from stem_fission import StemSeparator
        # Its own choice on CUDA is bfloat16. A GPU before the RTX 30 series has no compact attention for it in PyTorch,
        # which then takes twice the memory and ten times as long. float16 has it, and sounds the same.
        dtype = None
        if str(self.device).startswith("cuda") and not torch.cuda.is_bf16_supported(including_emulation=False):
            dtype = torch.float16
        return StemSeparator.from_pretrained(self.MODELS[self.model_name], device=self.device, dtype=dtype)

    def split(self, wav, rate, on_progress):
        # It resamples by itself. Its encoder is called once for each chunk, as StemSeparator._separate_song cuts them
        from stem_fission.pipeline import CHUNK_LENGTH, SAMPLE_RATE
        length = -(-wav.shape[-1] * SAMPLE_RATE // rate)
        hop = CHUNK_LENGTH // self.model.overlap
        margin = CHUNK_LENGTH - hop
        padding = margin if length > 2 * margin else 0
        with counting([self.model.encoder], -(-(padding + length) // hop), on_progress):
            return self.model.separate(wav, rate)


@contextmanager
def counting(modules, total, on_progress):
    """Tells on_progress how far a separation is. Neither engine has a progress callback, so the calls of its modules
    are counted against the total it will make."""
    calls = [0]

    def counted(module, args):
        calls[0] += 1
        on_progress(min(0.99, calls[0] / total))
    hooks = [m.register_forward_pre_hook(counted) for m in modules] if on_progress else []
    try:
        yield
    finally:
        for hook in hooks:
            hook.remove()


def separator_for(model, device="auto", shifts=1):
    """The separator that runs a model, by the name given to --model. Any name it does not know is Demucs's."""
    if model in StemFission.MODELS:
        return StemFission(model, device)
    return Demucs(model, device, shifts)


def fit(samples, frames):
    from .wav import fit as fit_frames
    return fit_frames(samples.astype(np.float32), frames)
