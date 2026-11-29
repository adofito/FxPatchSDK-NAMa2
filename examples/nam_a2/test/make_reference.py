#!/usr/bin/env python3
"""Independent reference for the A2-Lite engine test.

Writes a guitar-like test signal and the output of a straightforward double-precision NumPy
implementation of A2-Lite, computed directly from the weights in a .nam file.

Usage: make_reference.py capture.nam input.f32 reference.f32
"""

import json
import sys

import numpy as np

SAMPLE_RATE = 48000
CHANNELS = 3
KERNELS = [6] * 14 + [15, 15] + [6] * 7
DILATIONS = [1, 3, 7, 17, 41, 101, 239] * 2 + [1, 13] + [1, 3, 7, 17, 41, 101, 239]
HEAD_TAPS = 16
PREWARM = 6347


def make_signal():
    """Plucked notes at several levels with quiet gaps, a chord, and a little input noise."""
    signal = np.zeros(SAMPLE_RATE * 12)

    def pluck(start, frequency, level):
        count = min(SAMPLE_RATE * 2, len(signal) - start)
        t = np.arange(count) / SAMPLE_RATE
        value = np.zeros(count)
        for harmonic in range(1, 13):
            f = frequency * harmonic
            if f > 8000:
                break
            value += np.exp(-t * (1.5 + 0.8 * harmonic)) * np.sin(2 * np.pi * f * t) / harmonic
        signal[start : start + count] += level * np.minimum(1.0, t * 500) * value * 0.6

    notes = [82.41, 110.0, 146.83, 196.0, 246.94, 329.63, 440.0, 659.26]
    levels = [0.02, 0.1, 0.3, 0.6, 0.9, 0.3, 0.1, 0.5]
    for n, (note, level) in enumerate(zip(notes, levels)):
        pluck(n * SAMPLE_RATE, note, level)
    for offset, note in ((0, 82.41), (300, 123.47), (600, 164.81)):
        pluck(9 * SAMPLE_RATE + offset, note, 0.4)
    signal += np.random.default_rng(1).uniform(-1e-4, 1e-4, len(signal))
    return signal.astype(np.float32)


def delayed(a, delay):
    """a shifted later by `delay` samples, with zeros before the start."""
    if delay == 0:
        return a
    out = np.zeros_like(a)
    out[delay:] = a[:-delay]
    return out


def run_model(weights, x):
    """A2-Lite forward pass over the whole signal, in double precision."""
    w = np.asarray(weights, dtype=np.float64)
    pos = 0

    def take(count):
        nonlocal pos
        values = w[pos : pos + count]
        pos += count
        return values

    # Start from a settled state, as the engines do: silence for one receptive field.
    x = np.concatenate([np.zeros(PREWARM), x.astype(np.float64)])
    h = x[:, None] * take(CHANNELS)[None, :]
    head_sum = np.zeros_like(h)

    for kernel, dilation in zip(KERNELS, DILATIONS):
        conv = take(kernel * CHANNELS * CHANNELS).reshape(CHANNELS, CHANNELS, kernel)  # [out][in][tap]
        conv_bias = take(CHANNELS)
        mixin = take(CHANNELS)
        one = take(CHANNELS * CHANNELS).reshape(CHANNELS, CHANNELS)  # [out][in]
        one_bias = take(CHANNELS)

        z = np.tile(conv_bias, (len(x), 1))
        for tap in range(kernel):
            # Tap kernel-1 is the current sample.
            z += delayed(h, (kernel - 1 - tap) * dilation) @ conv[:, :, tap].T
        z += x[:, None] * mixin[None, :]
        z = np.where(z >= 0, z, 0.01 * z)
        head_sum += z
        h = h + z @ one.T + one_bias

    head = take(CHANNELS * HEAD_TAPS).reshape(CHANNELS, HEAD_TAPS)  # [in][tap]
    head_bias = take(1)[0]
    head_scale = take(1)[0]
    assert pos == len(w), "weight count does not match A2-Lite"

    y = np.full(len(x), head_bias)
    for tap in range(HEAD_TAPS):
        y += delayed(head_sum, HEAD_TAPS - 1 - tap) @ head[:, tap]
    return (head_scale * y)[PREWARM:]


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    with open(sys.argv[1]) as source:
        model = json.load(source)
    if model.get("architecture") == "SlimmableContainer":
        candidates = [sub["model"] for sub in model["config"]["submodels"]]
    else:
        candidates = [model]
    lite = next(m for m in candidates if m["config"]["layers"][0]["channels"] == CHANNELS)

    signal = make_signal()
    reference = run_model(lite["weights"], signal)
    signal.tofile(sys.argv[2])
    reference.astype(np.float32).tofile(sys.argv[3])
    print(f"wrote {len(signal)} samples; reference peak {np.abs(reference).max():.4f}")


if __name__ == "__main__":
    main()
