// SPDX-License-Identifier: AGPL-3.0-or-later
//! Décodage audio natif sans `ffmpeg` via `symphonia` (OGG/Vorbis, FLAC, WAV, MP3)
//! avec garde-fous de sécurité (path traversal, UNC/Verbatim, TOCTOU, bombes OOM,
//! valeurs non finies) et rééchantillonnage sinc fenêtré Kaiser-Bessel adaptatif en Rust pur.

use std::f64::consts::PI;
use std::fs::File;
use std::path::{Component, Path, Prefix};

use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{DecoderOptions, CODEC_TYPE_NULL};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const MAX_AUDIO_FILE_BYTES: u64 = 256 * 1024 * 1024; // 256 Mo
const MIN_SAMPLE_RATE: usize = 16; // Couvre l'hydroacoustique infrasonore jusqu'à 768 kHz ultrasonore
const MAX_SAMPLE_RATE: usize = 768_000;
const MAX_UPSAMPLE_RATIO: f64 = 64.0;
const MAX_DECODED_SAMPLES: usize = 32_000_000; // 256 Mo en f64 (compatible machines 2–4 Go RAM)
const MAX_OUTPUT_SAMPLES: usize = 32_000_000; // 256 Mo en f64 (pic <= 512 Mo au rééchantillonnage)
const MAX_CHANNELS: usize = 64;
const MAX_CONSECUTIVE_ERRORS: usize = 1024;

#[derive(Debug)]
pub enum AudioError {
    NotFound(String),
    Invalid(String),
}

/// Valide un chemin de fichier audio contre le path traversal, UNC/Verbatim et ADS.
fn validate_audio_path(path_str: &str) -> Result<&Path, AudioError> {
    if path_str.is_empty() || path_str.contains('\0') {
        return Err(AudioError::Invalid(
            "Chemin audio vide ou contenant un octet nul.".into(),
        ));
    }
    // Rejet explicite de tout chemin UNC/réseau sur toutes les plateformes (Windows, macOS, Linux)
    if path_str.starts_with(r"\\") || path_str.starts_with("//") {
        return Err(AudioError::Invalid(format!(
            "Préfixe de chemin non autorisé (UNC/réseau) : {path_str}"
        )));
    }

    // Rejet explicite de tout segment ".." sur '/' ou '\' (y compris sous \\?\)
    for seg in path_str.split(['/', '\\']) {
        if seg == ".." {
            return Err(AudioError::Invalid(format!(
                "Chemin audio invalide (path traversal '..' interdit) : {path_str}"
            )));
        }
    }

    let path = Path::new(path_str);
    for comp in path.components() {
        match comp {
            Component::ParentDir => {
                return Err(AudioError::Invalid(format!(
                    "Chemin audio invalide (path traversal '..' interdit) : {path_str}"
                )));
            }
            Component::Prefix(pref) => match pref.kind() {
                Prefix::Verbatim(_)
                | Prefix::VerbatimUNC(_, _)
                | Prefix::VerbatimDisk(_)
                | Prefix::DeviceNS(_)
                | Prefix::UNC(_, _) => {
                    return Err(AudioError::Invalid(format!(
                        "Préfixe de chemin non autorisé (UNC/Verbatim/DeviceNS) : {path_str}"
                    )));
                }
                Prefix::Disk(_) => {
                    let bytes = path_str.as_bytes();
                    if bytes.get(1) == Some(&b':')
                        && !matches!(bytes.get(2), Some(b'/' | b'\\'))
                    {
                        return Err(AudioError::Invalid(format!(
                            "Chemin relatif au lecteur non autorisé (ex. C:rel.wav) : {path_str}"
                        )));
                    }
                }
            },
            Component::Normal(os_str) if os_str.to_string_lossy().contains(':') => {
                return Err(AudioError::Invalid(format!(
                    "Chemin audio invalide (flux ADS / ':' interdit dans un composant) : {path_str}"
                )));
            }
            _ => {}
        }
    }
    Ok(path)
}

/// Rejette les liens symboliques et points d'analyse / jonctions NTFS sur le chemin et ses ancêtres existants.
fn reject_symlinks_and_reparse_points(path: &Path, path_str: &str) -> Result<(), AudioError> {
    for anc in path.ancestors() {
        if anc.as_os_str().is_empty() {
            continue;
        }
        if let Ok(m) = std::fs::symlink_metadata(anc) {
            if m.file_type().is_symlink() {
                return Err(AudioError::Invalid(format!(
                    "Liens symboliques interdits dans le chemin audio : {path_str}"
                )));
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
                if (m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                    return Err(AudioError::Invalid(format!(
                        "Points d'analyse / jonctions NTFS interdits : {path_str}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Fonction de Bessel modifiée de première espèce d'ordre 0 : I_0(x).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    let half_x_sq = 0.25 * x * x;
    for k in 1..=25 {
        let kf = k as f64;
        term *= half_x_sq / (kf * kf);
        sum += term;
        if term < 1e-15 * sum {
            break;
        }
    }
    sum
}

/// Étage unitaire sinc fenêtré Kaiser-Bessel (beta = 8.0, > 80 dB pour ratio >= 0.25).
fn resample_mono_sinc_stage(input: &[f64], ratio: f64) -> Result<Vec<f64>, AudioError> {
    if input.is_empty() || (ratio - 1.0).abs() <= 1e-12 {
        return Ok(input.to_vec());
    }
    let out_len_f = ((input.len() as f64) * ratio).round().max(1.0);
    if !out_len_f.is_finite() || out_len_f > (MAX_OUTPUT_SAMPLES as f64) {
        return Err(AudioError::Invalid(format!(
            "Taille de sortie rééchantillonnée excessive ({out_len_f} > {MAX_OUTPUT_SAMPLES})."
        )));
    }
    let out_len = out_len_f as usize;
    let mut output = Vec::new();
    output
        .try_reserve_exact(out_len)
        .map_err(|_| AudioError::Invalid("Allocation mémoire refusée pour le rééchantillonnage.".into()))?;

    let cutoff = ratio.min(1.0);
    // Rayon adaptatif proportionnel au facteur de décimation (plafonné à 128 ; à ratio >= 0.25, radius <= 64 = 16 lobes)
    let radius: isize = ((16.0 / cutoff).ceil() as isize).clamp(16, 128);
    let radius_f = radius as f64;
    let beta = 8.0_f64;
    let inv_i0_beta = 1.0 / bessel_i0(beta);
    let n_in = input.len() as isize;

    for i in 0..out_len {
        let src_pos = (i as f64) / ratio;
        let center = src_pos.floor() as isize;
        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;

        let k_start = center.saturating_sub(radius).saturating_add(1).max(0);
        let k_end = center.saturating_add(radius).min(n_in - 1);
        for k in k_start..=k_end {
            let x = src_pos - (k as f64);
            let u = x / radius_f;
            if u.abs() >= 1.0 {
                continue;
            }
            let sinc = if x.abs() < 1e-12 {
                cutoff
            } else {
                let px = PI * x;
                (px * cutoff).sin() / px
            };
            let kaiser = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) * inv_i0_beta;
            let w = sinc * kaiser;
            acc += input[k as usize] * w;
            w_sum += w;
        }
        output.push(if w_sum.abs() > 1e-12 { acc / w_sum } else { 0.0 });
    }
    Ok(output)
}

/// P4 : Rééchantillonnage passe-bas sinc fenêtré Kaiser-Bessel adaptatif multi-étages
/// (décimation par étages <= 4x garantissant > 80 dB d'anti-repliement à tout ratio).
fn resample_mono_sinc(
    input: &[f64],
    src_sr: usize,
    dst_sr: usize,
) -> Result<Vec<f64>, AudioError> {
    if src_sr == dst_sr || input.is_empty() {
        return Ok(input.to_vec());
    }
    let ratio = (dst_sr as f64) / (src_sr as f64);
    if !ratio.is_finite() || ratio <= 0.0 || ratio > MAX_UPSAMPLE_RATIO {
        return Err(AudioError::Invalid(format!(
            "Facteur de suréchantillonnage excessif ({src_sr} Hz -> {dst_sr} Hz, max {MAX_UPSAMPLE_RATIO}x)."
        )));
    }
    if src_sr <= dst_sr.saturating_mul(4) {
        return resample_mono_sinc_stage(input, ratio);
    }

    let mut cur_sr = src_sr;
    let mut cur_buf = input.to_vec();
    while cur_sr > dst_sr.saturating_mul(4) {
        let next_sr = (cur_sr / 4).max(dst_sr);
        let stage_ratio = (next_sr as f64) / (cur_sr as f64);
        cur_buf = resample_mono_sinc_stage(&cur_buf, stage_ratio)?;
        cur_sr = next_sr;
    }
    if cur_sr != dst_sr {
        let final_ratio = (dst_sr as f64) / (cur_sr as f64);
        cur_buf = resample_mono_sinc_stage(&cur_buf, final_ratio)?;
    }
    Ok(cur_buf)
}

/// Décode un fichier audio (OGG/Vorbis, FLAC, WAV, MP3) en signal mono `f64` à `target_sr` Hz.
pub fn decode_audio_mono_core(path_str: &str, target_sr: usize) -> Result<Vec<f64>, AudioError> {
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&target_sr) {
        return Err(AudioError::Invalid(format!(
            "target_sr doit être dans [{MIN_SAMPLE_RATE}, {MAX_SAMPLE_RATE}] (reçu : {target_sr})."
        )));
    }
    let path = validate_audio_path(path_str)?;
    reject_symlinks_and_reparse_points(path, path_str)?;

    // Ouverture d'abord puis fstat sur le descripteur (évite TOCTOU)
    let file = File::open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            AudioError::NotFound(format!("Fichier audio introuvable : {path_str}"))
        } else {
            AudioError::Invalid(format!(
                "Impossible d'ouvrir le fichier audio ({path_str}) : {e}"
            ))
        }
    })?;
    let meta = file.metadata().map_err(|e| {
        AudioError::Invalid(format!(
            "Impossible de lire les métadonnées ({path_str}) : {e}"
        ))
    })?;
    if !meta.is_file() {
        return Err(AudioError::Invalid(format!(
            "Le chemin n'est pas un fichier régulier : {path_str}"
        )));
    }
    let file_size = meta.len();
    if file_size == 0 {
        return Err(AudioError::Invalid(format!(
            "Fichier audio vide : {path_str}"
        )));
    }
    if file_size > MAX_AUDIO_FILE_BYTES {
        return Err(AudioError::Invalid(format!(
            "Fichier audio trop volumineux ({file_size} octets > {MAX_AUDIO_FILE_BYTES})."
        )));
    }

    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let norm_ext = if ext.eq_ignore_ascii_case("oga") {
            "ogg"
        } else {
            ext
        };
        hint.with_extension(norm_ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| {
            AudioError::Invalid(format!("Format audio non reconnu ou corrompu ({path_str}) : {e}"))
        })?;

    let mut format = probed.format;
    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .ok_or_else(|| {
            AudioError::Invalid(format!("Aucune piste audio décodable dans {path_str}"))
        })?;

    let track_id = track.id;
    let src_sr = track
        .codec_params
        .sample_rate
        .ok_or_else(|| {
            AudioError::Invalid(format!(
                "Fréquence d'échantillonnage inconnue dans {path_str}"
            ))
        })? as usize;
    if !(MIN_SAMPLE_RATE..=MAX_SAMPLE_RATE).contains(&src_sr) {
        return Err(AudioError::Invalid(format!(
            "Fréquence d'échantillonnage source hors bornes ({src_sr} Hz) dans {path_str}"
        )));
    }

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| AudioError::Invalid(format!("Codec audio non supporté ({path_str}) : {e}")))?;

    let mut mono_samples: Vec<f64> = Vec::new();
    let mut sample_buf: Option<SampleBuffer<f64>> = None;
    let mut consecutive_errors = 0_usize;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(ref io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                consecutive_errors += 1;
                if consecutive_errors > MAX_CONSECUTIVE_ERRORS {
                    return Err(AudioError::Invalid(format!(
                        "Trop de réinitialisations consécutives dans {path_str}"
                    )));
                }
                decoder.reset();
                continue;
            }
            Err(e) => {
                return Err(AudioError::Invalid(format!(
                    "Erreur de lecture paquet audio ({path_str}) : {e}"
                )));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                consecutive_errors = 0;
                let spec = *decoded.spec();
                if spec.rate as usize != src_sr {
                    return Err(AudioError::Invalid(format!(
                        "Changement de fréquence d'échantillonnage en cours de flux ({} != {src_sr}) dans {path_str}",
                        spec.rate
                    )));
                }
                let n_channels = spec.channels.count();
                if n_channels == 0 || n_channels > MAX_CHANNELS {
                    return Err(AudioError::Invalid(format!(
                        "Nombre de canaux invalide ({n_channels}) dans {path_str}"
                    )));
                }
                let required_samples = decoded
                    .capacity()
                    .checked_mul(n_channels)
                    .ok_or_else(|| AudioError::Invalid("Débordement de capacité tampon audio.".into()))?;
                let duration = decoded.capacity() as u64;
                let buf = match sample_buf {
                    Some(ref mut b) if b.capacity() >= required_samples => b,
                    _ => {
                        sample_buf = Some(SampleBuffer::<f64>::new(duration, spec));
                        sample_buf.as_mut().expect("sample_buf just initialized")
                    }
                };
                buf.copy_interleaved_ref(decoded);
                let interleaved = buf.samples();
                let n_frames = interleaved.len() / n_channels;
                if mono_samples.len().saturating_add(n_frames) > MAX_DECODED_SAMPLES {
                    return Err(AudioError::Invalid(format!(
                        "Plafond d'échantillons décodés dépassé ({MAX_DECODED_SAMPLES}) pour {path_str}"
                    )));
                }
                mono_samples
                    .try_reserve(n_frames)
                    .map_err(|_| AudioError::Invalid("Allocation mémoire refusée lors du décodage.".into()))?;

                let inv_ch = 1.0 / (n_channels as f64);
                for frame in interleaved.chunks_exact(n_channels) {
                    let mut sum = 0.0_f64;
                    for &sf in frame {
                        if !sf.is_finite() {
                            return Err(AudioError::Invalid(format!(
                                "Signal PCM non fini (NaN/Inf) décodé pour {path_str}"
                            )));
                        }
                        sum += sf;
                    }
                    mono_samples.push(sum * inv_ch);
                }
            }
            Err(SymphoniaError::DecodeError(_)) => {
                consecutive_errors += 1;
                if consecutive_errors > MAX_CONSECUTIVE_ERRORS {
                    return Err(AudioError::Invalid(format!(
                        "Trop d'erreurs de décodage consécutives dans {path_str}"
                    )));
                }
                continue;
            }
            Err(SymphoniaError::IoError(ref io_err))
                if io_err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => {
                return Err(AudioError::Invalid(format!(
                    "Erreur de décodage audio ({path_str}) : {e}"
                )));
            }
        }
    }

    if mono_samples.is_empty() {
        return Err(AudioError::Invalid(format!(
            "Aucun échantillon audio décodé pour {path_str}"
        )));
    }

    let resampled = resample_mono_sinc(&mono_samples, src_sr, target_sr)?;
    if !resampled.iter().all(|v| v.is_finite()) {
        return Err(AudioError::Invalid(format!(
            "Signal PCM non fini après rééchantillonnage pour {path_str}"
        )));
    }

    Ok(resampled)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reject_path_traversal_and_unc() {
        assert!(validate_audio_path("../secret.wav").is_err());
        assert!(validate_audio_path("a/b/../../c.ogg").is_err());
        assert!(validate_audio_path(r"\\?\C:/foo/../bar.ogg").is_err());
        let unc_probe = format!("{0}{0}server{0}share{0}audio.wav", '\\');
        assert!(validate_audio_path(&unc_probe).is_err());
        assert!(validate_audio_path("").is_err());
        assert!(validate_audio_path("foo\0bar.wav").is_err());
    }

    #[test]
    fn test_resample_identity() {
        let sig = vec![0.1, -0.2, 0.3, -0.4];
        let out = resample_mono_sinc(&sig, 22050, 22050).unwrap();
        assert_eq!(out, sig);
    }

    #[test]
    fn test_redteam_audio_ads_upsample_and_multistage_antialias() {
        assert!(validate_audio_path(":stream").is_err());
        assert!(validate_audio_path("C:relative.wav").is_err());
        assert!(validate_audio_path("foo.wav:ads").is_err());

        // Suréchantillonnage > 64x refusé
        let tiny = vec![0.1; 16];
        assert!(resample_mono_sinc(&tiny, 16, 768_000).is_err());

        // Décimation 16x (192 kHz -> 12 kHz) sur un sinus à 9 kHz (> Nyquist 6 kHz) : réjection > 75 dB
        let src_sr = 192_000_usize;
        let dst_sr = 12_000_usize;
        let n = 192_000 / 5; // 0.2 s
        let sig: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 9_000.0 * (i as f64) / (src_sr as f64)).sin())
            .collect();
        let dec = resample_mono_sinc(&sig, src_sr, dst_sr).unwrap();
        // Ignorer les bords transitoires du filtre
        let trim = 128;
        let mid = &dec[trim..dec.len() - trim];
        let rms = (mid.iter().map(|v| v * v).sum::<f64>() / (mid.len() as f64)).sqrt();
        let db = 20.0 * (rms / (0.5_f64).sqrt()).max(1e-15).log10();
        assert!(db < -75.0, "Réjection anti-repliement 16x insuffisante : {db:.2} dB");
    }

    #[test]
    fn test_ram_cap_permacomputing() {
        const { assert!(MAX_DECODED_SAMPLES <= 32_000_000) };
        const { assert!(MAX_OUTPUT_SAMPLES <= 32_000_000) };
        let small = vec![0.1_f64; 1024];
        let huge_ratio = (MAX_OUTPUT_SAMPLES as f64) / (small.len() as f64) + 1.0;
        assert!(resample_mono_sinc_stage(&small, huge_ratio).is_err());
    }
}
