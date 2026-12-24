use air_mie::audio::{
    fft_radix2, hz_to_mel, mel_to_hz, AudioSpectrogramExtractor, HOP_LENGTH, N_FFT, N_FREQS,
    WIN_LENGTH,
};
use std::f32::consts::PI;

fn peak_mel_bin(spec: &[f32], n_mels: usize) -> usize {
    let num_frames = spec.len() / n_mels;
    let mut avg = vec![0.0_f32; n_mels];
    for f in 0..num_frames {
        for m in 0..n_mels {
            avg[m] += spec[f * n_mels + m];
        }
    }
    avg.iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(idx, _)| idx)
        .unwrap()
}

#[test]
fn test_mel_hz_roundtrip() {
    for &hz in &[0.0_f32, 100.0, 440.0, 1000.0, 4000.0, 8000.0] {
        let back = mel_to_hz(hz_to_mel(hz));
        assert!((back - hz).abs() < 1e-2, "hz={hz}, back={back}");
    }
}

#[test]
fn test_radix2_fft_pure_tone_and_parseval() {
    let bin = 16usize;
    let mut re = [0.0_f32; N_FFT];
    let mut im = [0.0_f32; N_FFT];
    for (n, sample) in re.iter_mut().enumerate() {
        *sample = (2.0 * PI * bin as f32 * n as f32 / N_FFT as f32).cos();
    }
    let time_energy: f32 = re.iter().map(|x| x * x).sum();

    fft_radix2(&mut re, &mut im);

    let freq_energy: f32 = re.iter().zip(im.iter()).map(|(r, i)| r * r + i * i).sum();
    // Parseval's theorem: sum |X[k]|^2 == N * sum |x[n]|^2
    assert!((freq_energy - N_FFT as f32 * time_energy).abs() < 1e-1);

    let mags: Vec<f32> = (0..N_FREQS)
        .map(|k| re[k] * re[k] + im[k] * im[k])
        .collect();
    let max_k = mags
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    assert_eq!(max_k, bin);
}

#[test]
fn test_mel_filterbank_every_band_has_support() {
    let n_mels = 80;
    let extractor = AudioSpectrogramExtractor::new(16_000, n_mels);
    let fb = extractor.filterbank();
    assert_eq!(fb.len(), n_mels * N_FREQS);

    for m in 0..n_mels {
        let sum: f32 = fb[m * N_FREQS..(m + 1) * N_FREQS].iter().sum();
        assert!(sum > 0.0, "Mel filter {m} has zero support");
    }
}

#[test]
fn test_low_vs_high_sine_tone_mel_response() {
    let sample_rate = 16_000;
    let n_mels = 80;
    let extractor = AudioSpectrogramExtractor::new(sample_rate, n_mels);

    let num_samples = WIN_LENGTH + 4 * HOP_LENGTH; // 5 frames
    let low_pcm: Vec<f32> = (0..num_samples)
        .map(|n| (2.0 * PI * 300.0 * n as f32 / sample_rate as f32).sin())
        .collect();
    let high_pcm: Vec<f32> = (0..num_samples)
        .map(|n| (2.0 * PI * 4500.0 * n as f32 / sample_rate as f32).sin())
        .collect();

    let low_spec = extractor.pcm_to_log_mel(&low_pcm).unwrap();
    let high_spec = extractor.pcm_to_log_mel(&high_pcm).unwrap();

    assert_eq!(low_spec.len(), 5 * n_mels);
    assert_eq!(high_spec.len(), 5 * n_mels);

    let low_peak = peak_mel_bin(&low_spec, n_mels);
    let high_peak = peak_mel_bin(&high_spec, n_mels);

    // 300 Hz should peak in low mel bins (< 20); 4500 Hz should peak in high mel bins (> 55)
    assert!(
        low_peak < 20,
        "Expected 300 Hz peak in low mel bin, got {low_peak}"
    );
    assert!(
        high_peak > 55,
        "Expected 4500 Hz peak in high mel bin, got {high_peak}"
    );
    assert!(high_peak > low_peak + 35);
}

#[test]
fn test_empty_pcm_returns_error() {
    let extractor = AudioSpectrogramExtractor::new(16_000, 80);
    assert!(extractor.pcm_to_log_mel(&[]).is_err());
}

#[test]
fn test_short_pcm_single_frame() {
    let extractor = AudioSpectrogramExtractor::new(16_000, 40);
    let short = vec![0.1_f32; 128];
    let spec = extractor.pcm_to_log_mel(&short).unwrap();
    assert_eq!(spec.len(), 40);
}
