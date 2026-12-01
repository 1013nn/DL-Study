"""Why the blanked FFT fails in some conditions: the same detected mask applied to the record and to the same
record without the interference (no learning).

    python -m analysis.fft_blanking      -> results/fft_blanking.txt

512-point FFT with a Blackman-Harris window and log-parabolic interpolation, tuned envelope detector (guard 8),
2000 test records per condition at SNR 12 dB.
"""
import numpy as np

import sim
from classic import TUNED_DETECTOR
from classic import blackman_harris
from classic import envelope_keep
from classic import fft_peak
from common import rmse
from common import write_text


def main():
    ts = sim.load_or_make_testset("data", 12.0, 2000)
    window = blackman_harris(512)
    to_range = sim.CFG.freq_to_range
    lines = ["# Blanked FFT, RMSE (m): mask + record | same mask + interference removed | no blanking | kept"]
    for c in sim.INTERFERED:
        x = ts[f"{c}/x"].astype(np.float64)
        xc = ts[f"{c}/x_clean"].astype(np.float64)
        R = ts[f"{c}/R"]
        keep = envelope_keep(x, **TUNED_DETECTOR)
        masked = rmse(to_range(fft_peak(x * keep, 512, window, interp=True)) - R)
        removed = rmse(to_range(fft_peak(xc * keep, 512, window, interp=True)) - R)
        plain = rmse(to_range(fft_peak(x, 512, window, interp=True)) - R)
        lines.append(f"{c:12s} {masked:7.2f} | {removed:6.2f} | {plain:7.2f} | {100 * keep.mean():.1f} %")
    write_text("fft_blanking.txt", lines)


if __name__ == "__main__":
    main()
