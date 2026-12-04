import gc
import logging
import math
import traceback

import numpy as np
import scipy.fftpack
import scipy.signal
import soundfile as sf

TARGET_SR = 22050
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128
N_MFCC = 40


def _hz_to_mel(frequencies):
    """Convert Hz to Slaney mel scale (matching librosa's default htk=False)."""
    f_min = 0.0
    f_sp = 200.0 / 3
    mels = (frequencies - f_min) / f_sp
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        frequencies >= min_log_hz,
        min_log_mel + np.log(np.maximum(frequencies, 1e-10) / min_log_hz) / logstep,
        mels,
    )


def _mel_to_hz(mels):
    """Convert Slaney mel scale back to Hz (matching librosa's default htk=False)."""
    f_min = 0.0
    f_sp = 200.0 / 3
    freqs = f_min + f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(
        mels >= min_log_mel,
        min_log_hz * np.exp(logstep * (mels - min_log_mel)),
        freqs,
    )


def _build_mel_filterbank(sr=TARGET_SR, n_fft=N_FFT, n_mels=N_MELS):
    """Build a Slaney-normalized Mel filterbank matrix without librosa/numba."""
    fftfreqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel_f = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2.0), n_mels + 2))
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)
    weights = np.zeros((n_mels, len(fftfreqs)), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, np.newaxis]
    return weights


_MEL_FILTERBANK = _build_mel_filterbank()
_HANN_WINDOW = np.hanning(N_FFT + 1)[:-1]


def _resample_audio(audio, orig_sr, target_sr=TARGET_SR):
    """Resample audio to target_sr using pure scipy (safe without resampy/numba)."""
    if orig_sr == target_sr:
        return audio
    divisor = math.gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // divisor
    down = int(orig_sr) // divisor
    if up <= 1000 and down <= 1000:
        return scipy.signal.resample_poly(audio, up, down)
    num_samples = max(1, int(len(audio) * float(target_sr) / orig_sr))
    return scipy.signal.resample(audio, num_samples)


def extract_features(file_path, max_pad_len=400, augment=False):
    """
    Extracts Librosa-equivalent 40-band MFCC features using pure NumPy/SciPy
    and soundfile, matching best_model.pth training features while bypassing
    Librosa, Numba, and Resampy for low-memory Render deployments.
    """
    try:
        audio, sample_rate = sf.read(file_path, dtype='float64')

        if audio is None or len(audio) == 0:
            return None

        # Convert stereo to mono if necessary
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Resample to 22050 Hz if needed
        if sample_rate != TARGET_SR:
            audio = _resample_audio(audio, sample_rate, TARGET_SR)
            sample_rate = TARGET_SR

        # Truncate audio to max 10 seconds to save memory
        max_length = sample_rate * 10
        if len(audio) > max_length:
            audio = audio[:max_length]

        if augment:
            logging.warning("Data augmentation skipped: natively requires Librosa/Numba.")

        # Center-pad like librosa.stft(center=True, pad_mode='constant')
        padded = np.pad(audio, N_FFT // 2, mode='constant')
        frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP_LENGTH]
        power_spec = np.abs(np.fft.rfft(frames * _HANN_WINDOW, axis=1)).T ** 2

        mel_spec = np.dot(_MEL_FILTERBANK, power_spec)
        log_spec = 10.0 * np.log10(np.maximum(1e-10, mel_spec))
        log_spec = np.maximum(log_spec, log_spec.max() - 80.0)

        mfccs = scipy.fftpack.dct(log_spec, axis=0, type=2, norm='ortho')[:N_MFCC]

        del audio, padded, frames, power_spec, mel_spec, log_spec
        gc.collect()

        current_len = mfccs.shape[1]
        if current_len > max_pad_len:
            mfccs = mfccs[:, :max_pad_len]
        elif current_len < max_pad_len:
            pad_width = max_pad_len - current_len
            mfccs = np.pad(mfccs, pad_width=((0, 0), (0, pad_width)), mode='constant')

        return mfccs

    except Exception as e:
        logging.error(traceback.format_exc())
        print(f"Error encountered while parsing file: {file_path}")
        print(f"Exception details: {e}")
        return None
