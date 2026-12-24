use air_core::error::{AirError, Result};
use std::f32::consts::PI;

pub const N_FFT: usize = 512;
pub const HOP_LENGTH: usize = 160;
pub const WIN_LENGTH: usize = 400;
pub const N_FREQS: usize = N_FFT / 2 + 1;

/// Convert frequency in Hz to HTK Mel scale.
#[inline]
pub fn hz_to_mel(hz: f32) -> f32 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

/// Convert HTK Mel scale value back to frequency in Hz.
#[inline]
pub fn mel_to_hz(mel: f32) -> f32 {
    700.0 * (10.0_f32.powf(mel / 2595.0) - 1.0)
}

/// In-place iterative radix-2 Cooley-Tukey FFT.
/// `re` and `im` must have equal power-of-two length.
pub fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Cooley-Tukey butterfly stages
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let angle_step = -2.0 * PI / len as f32;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let angle = angle_step * k as f32;
                let (w_im, w_re) = angle.sin_cos();
                let u = start + k;
                let v = u + half;
                let t_re = w_re * re[v] - w_im * im[v];
                let t_im = w_re * im[v] + w_im * re[v];
                re[v] = re[u] - t_re;
                im[v] = im[u] - t_im;
                re[u] += t_re;
                im[u] += t_im;
            }
        }
        len <<= 1;
    }
}

pub struct AudioSpectrogramExtractor {
    sample_rate: usize,
    n_mels: usize,
    hann_window: Vec<f32>,
    mel_filterbank: Vec<f32>, // [n_mels, N_FREQS]
}

impl AudioSpectrogramExtractor {
    pub fn new(sample_rate: usize, n_mels: usize) -> Self {
        let hann_window: Vec<f32> = (0..WIN_LENGTH)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * n as f32 / WIN_LENGTH as f32).cos()))
            .collect();

        let mel_filterbank = Self::build_mel_filterbank(sample_rate, n_mels);

        Self {
            sample_rate,
            n_mels,
            hann_window,
            mel_filterbank,
        }
    }

    fn build_mel_filterbank(sample_rate: usize, n_mels: usize) -> Vec<f32> {
        if sample_rate == 0 || n_mels == 0 {
            return Vec::new();
        }
        let f_min = 0.0_f32;
        let f_max = sample_rate as f32 * 0.5;
        let mel_min = hz_to_mel(f_min);
        let mel_max = hz_to_mel(f_max);

        let num_pts = n_mels + 2;
        let hz_pts: Vec<f32> = (0..num_pts)
            .map(|i| {
                let mel = mel_min + (mel_max - mel_min) * (i as f32 / (n_mels + 1) as f32);
                mel_to_hz(mel)
            })
            .collect();

        let bin_hz = sample_rate as f32 / N_FFT as f32;
        let mut fb = vec![0.0_f32; n_mels * N_FREQS];

        for m in 0..n_mels {
            let f_left = hz_pts[m];
            let f_center = hz_pts[m + 1];
            let f_right = hz_pts[m + 2];
            let left_span = (f_center - f_left).max(1e-6);
            let right_span = (f_right - f_center).max(1e-6);
            let enorm = 2.0 / (f_right - f_left).max(1e-6);

            let row = &mut fb[m * N_FREQS..(m + 1) * N_FREQS];
            for (k, weight) in row.iter_mut().enumerate() {
                let freq = k as f32 * bin_hz;
                if freq >= f_left && freq <= f_right {
                    let lower = (freq - f_left) / left_span;
                    let upper = (f_right - freq) / right_span;
                    *weight = lower.min(upper).max(0.0) * enorm;
                }
            }
        }

        fb
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub fn n_mels(&self) -> usize {
        self.n_mels
    }

    pub fn filterbank(&self) -> &[f32] {
        &self.mel_filterbank
    }

    pub fn num_frames(&self, num_samples: usize) -> usize {
        if num_samples == 0 {
            0
        } else if num_samples < WIN_LENGTH {
            1
        } else {
            (num_samples - WIN_LENGTH) / HOP_LENGTH + 1
        }
    }

    /// Compute row-major `[num_frames, n_mels]` log-Mel spectrogram from mono PCM samples.
    pub fn pcm_to_log_mel(&self, pcm_samples: &[f32]) -> Result<Vec<f32>> {
        if pcm_samples.is_empty() {
            return Err(AirError::Mie("Empty PCM audio input".into()));
        }
        if self.sample_rate == 0 || self.n_mels == 0 {
            return Err(AirError::Mie(
                "Invalid spectrogram config: sample_rate and n_mels must be > 0".into(),
            ));
        }

        let num_frames = self.num_frames(pcm_samples.len());
        let mut mel_spectrogram = vec![0.0_f32; num_frames * self.n_mels];
        let mut re = [0.0_f32; N_FFT];
        let mut im = [0.0_f32; N_FFT];
        let mut power = [0.0_f32; N_FREQS];

        for frame in 0..num_frames {
            let start = frame * HOP_LENGTH;
            let avail = (pcm_samples.len() - start).min(WIN_LENGTH);

            re.fill(0.0);
            im.fill(0.0);
            for i in 0..avail {
                re[i] = pcm_samples[start + i] * self.hann_window[i];
            }

            fft_radix2(&mut re, &mut im);

            for k in 0..N_FREQS {
                power[k] = re[k] * re[k] + im[k] * im[k];
            }

            let out_frame = &mut mel_spectrogram[frame * self.n_mels..(frame + 1) * self.n_mels];
            for (m, out_val) in out_frame.iter_mut().enumerate() {
                let weights = &self.mel_filterbank[m * N_FREQS..(m + 1) * N_FREQS];
                let mel_energy: f32 = weights.iter().zip(power.iter()).map(|(&w, &p)| w * p).sum();
                *out_val = mel_energy.max(1e-10).ln();
            }
        }

        Ok(mel_spectrogram)
    }
}
