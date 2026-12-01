# Step-Size Placement in Complex Selective State-Space Models

Code for the study of where the input-dependent step size of a complex selective
state-space model (SSM) should act. The testbed is range estimation of one target from a frequency-modulated
continuous-wave (FMCW) radar record that contains an interference burst. Everything is simulated, and every number,
table, and figure of the paper comes from models trained with this code.

Four placements of the step size Δ differ only in the transition exponent of each complex mode:

| Placement | Transition exponent | `--variant` |
|---|---|---|
| Mamba-style | (−α + jω) Δ | `selective` |
| rotation-only | −α + jωΔ | `rot_sel` |
| decay-only | −αΔ + jω | `decay_sel` |
| decoupled | −α + jω | `decoupled` |

All four inject the input with the zero-order-hold gain κ(Δ) = (e^{AΔ} − 1)/A. The LTI control (`lti`) fixes Δ = 1.
Mamba-3-inspired (`m3_*`) and SPARC-inspired (`sparc*`) variants are also included.

## Contents

| File | Content |
|---|---|
| `sim.py` | FMCW simulator and the fixed test records |
| `model.py` | the SSM with all variants (`python model.py` runs a self-test) |
| `baselines.py` | CNN, 1D ResNet, GRU, Transformer, and MLP baselines |
| `classic.py` | FFT, least squares (LS), envelope detectors, masked LS (`python classic.py` evaluates them) |
| `common.py` | loading runs, prediction, statistics, and tables |
| `train.py` | one training run, written to `runs/<tag>/<variant>_s<seed>/` |
| `experiments.py` | every training run of the paper, grouped by experiment |

## Requirements

Python 3.10 or later with NumPy, PyTorch, and Matplotlib (`pip install -r requirements.txt`). The results were
produced with Python 3.13, NumPy 2.5, PyTorch 2.14 with CUDA 12.6 on one GTX 1050 Ti. The test records are generated
on first use into `data/` (about 50 MB per test SNR).

## Training

```
python train.py --variant decoupled --seed 20261112
python experiments.py --list
python experiments.py placements oracle --workers 2
python experiments.py all
```

Each run writes its weights (`ckpt.pt`), training log (`log.csv`), and test RMSE (`summary.json`). Finished runs are
skipped, so an interrupted queue can be restarted. Training all runs takes several days on one GTX 1050 Ti.

## Setup details

Simulator (`sim.py`):

- Waveform: bandwidth 15 MHz, chirp duration 1 ms, carrier 4 GHz. One static target with a range from
  U(100, 1000) m, so the beat frequency is 10 to 100 kHz. Amplitude U(0.7, 1.3), phase U(0, 2π).
- Simulation at 1.024 MHz, a 129-tap Hamming-windowed sinc low-pass filter (cutoff 120 kHz, unit DC gain, zero phase),
  and decimation by two to fs = 512 kHz and N = 512 real samples. The filter gain is 0.998 to 1.000 over the beat band.
- Noise: unit white Gaussian noise at 1.024 MHz before the filter, scaled per record by
  σ = sqrt(P_s / (10^(SNR/10) Σh²)), where P_s is the mean power of the filtered target, so the SNR is the per-sample
  SNR after the filter.
- Interference: a chirp with slope μ = ±2 f_cut / T_b, where T_b = duty × T, center t_c from U(T_b/2, T − T_b/2), and
  phase from U(0, 2π). Before the filter it is taper(|μ(t − t_c)|) cos(πμ(t − t_c)² + φ), with a taper that is one up to
  300 kHz and falls as a squared cosine to zero at 450 kHz. It passes the same filter and is scaled so that the SIR over
  the whole filtered record equals its target. The nominal burst is |t − t_c| ≤ T_b/2.
- Training: 6000 new records per epoch, half of them with interference (SIR from U(−20, 0) dB, duty from U(0.1, 0.5));
  validation on 2000 fixed records; test on 2000 fixed records per condition.

Estimator (`model.py`):

- Step size: Δ_n = softplus(wᵀ SiLU(conv(x̃))[n] + b) / ln 2 with a causal convolution (kernel 7, 16 channels), w drawn
  with a standard deviation of 0.01, and b = 0, so Δ ≈ 1 at initialization. x̃ is the record divided by its RMS value.
- 32 complex modes A_k = −α_k + jω_k with α_k = 0.005 and ω_k evenly spaced over 10 to 100 kHz at initialization.
- Readouts: time-averaged power p_k = log(mean_n |h_k[n]|² + 10⁻⁶) or final state p_k = log(|h_k[N−1]|² + 10⁻⁶), then a
  layer norm and an MLP with two hidden layers of 64 units.
- Mamba-3-inspired injection: u_{k,n} = Δ_n B_k [λ_n x̃[n] + (1 − λ_n) e^{s_{k,n}} x̃[n−1]] with x̃[−1] = 0. The
  coefficient of the previous sample is the transition factor of the current step, so it contains the data-dependent
  angle θ_{k,n} = ω_k + w_{θ,k}ᵀ f_n and, in the variants with a data-dependent decay, the decay multiplier. The
  weight λ_n = σ(w_λᵀ f_n + b_λ) is data dependent, shared by all modes, and starts at 0.5.

Training (`train.py`): AdamW, learning rate 10⁻³, weight decay 10⁻⁴ (zero on α_k, ω_k, B_k), batch 64, gradient
clipping at 1.0, at most 200 epochs, early stopping with a patience of 25 epochs on the validation RMSE. Seeds
20261112 to 20261116: five seeds for the four placements, the LTI control, and the learned-gate Euler runs; the first
three seeds otherwise. Oracle gate: Δ_n = 0.01 within ±16 samples of the nominal burst and Δ_n = 1 elsewhere.

Mamba-style initialization (`--dt-init 0.01`): the bias starts at b = ln(e^{0.01 ln 2} − 1) = −4.968, so
softplus(b) / ln 2 = 0.01. The model uses Δ_n = softplus(wᵀ f_n + b) / (0.01 ln 2), which starts at 1; this is the same
forward computation as the step size 0.01 Δ_n with A_k / 0.01 and B_k / 0.01, so the initial transition and input gain
are unchanged. All other parameters keep the initial values and the scale of the default run.

Statistics: for two models trained with the same seed, the RMSE ratio in each test condition and
its geometric mean over the conditions. Results give the range of this per-seed ratio, its geometric mean over seeds
with a nominal 95 % t interval (t = 4.303 for three seeds and 2.776 for five), and the number of seed-condition pairs in
which the first model had the lower RMSE.

Classical reference (`classic.py`):

- Masked LS fits one tone to the samples kept by an envelope detector. Default detector: moving RMS over 51 samples,
  threshold twice the 25th percentile of the record, guard of 16 samples. Tuned detector: 17 samples, 10th percentile,
  guard of 8 samples (chosen on validation records in a preliminary study).
- Full-record bound: var(f) ≥ 12 fs² / ((2π)² η N (N² − 1)) with η = SNR / (0.5 / Σh²). The factor 0.5 / Σh² = 2.19 is
  the noise density at the tone relative to the per-sample noise variance: the filter passes the tone at unit gain, and
  decimation by two halves the density of the white noise. Without interference, LS on the whole record (the filtered,
  colored noise remains) reached 1.00 times this bound on the 2000 standard test records at 12 dB and 1.02 times on the
  1000 new records of the sweep (0.0925 against 0.0907 m).
- Gapped bound: for each record, the samples outside the nominal burst ±16 with their original time indices n replace
  N (N² − 1) / 12 by Σ (n − n̄)², and the bound is reported as the RMS over records, sqrt(mean CRB_i).
