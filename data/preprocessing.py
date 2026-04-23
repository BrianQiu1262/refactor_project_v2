
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample
from sklearn.preprocessing import MinMaxScaler


def butter_bandpass_filter(data, lowcut, highcut, fs, order=2):
    nyquist_freq = 0.5 * fs
    low = lowcut / nyquist_freq
    high = highcut / nyquist_freq
    b, a = butter(order, [low, high], btype='band')
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        filtered_data[:, i] = filtfilt(b, a, data[:, i])
    return filtered_data


def butter_low_filter(data, fs, order):
    wn = 6 / (fs / 2)
    b, a = butter(order, wn, 'low')
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        filtered_data[:, i] = filtfilt(b, a, data[:, i])
    return filtered_data


def butter_notch_filter(data, cutoff, fs, order=4):
    q = 30
    b, a = iirnotch(cutoff, q, fs)
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        filtered_data[:, i] = filtfilt(b, a, data[:, i])
    return filtered_data


def butterworth_filter(data, cutoff_freq, order=2, sampling_freq=2000):
    nyquist_freq = 0.5 * sampling_freq
    normal_cutoff = cutoff_freq / nyquist_freq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    filtered_data = np.zeros_like(data)
    for i in range(data.shape[1]):
        filtered_data[:, i] = filtfilt(b, a, data[:, i])
    return filtered_data


def full_wave_rectification(signal):
    return np.abs(signal)


def z_score_normalization(data):
    mean_val = np.mean(data, axis=0)
    std_dev = np.std(data, axis=0)
    return (data - mean_val) / std_dev


def columnwise_z_score(data):
    z_score_data = np.zeros_like(data, dtype=float)
    for i in range(data.shape[1]):
        col_mean = np.mean(data[:, i])
        col_std = np.std(data[:, i])
        z_score_data[:, i] = (data[:, i] - col_mean) / col_std
    return z_score_data


def resample_2d_array(data, original_freq, target_freq):
    num_samples, num_columns = data.shape
    target_length = int(num_samples * (target_freq / original_freq))
    resampled_data = np.zeros((target_length, num_columns))
    for i in range(num_columns):
        resampled_data[:, i] = resample(data[:, i], target_length)
    return resampled_data


def process_data_without_norm(data):
    extracted_data = data[:, 0:8]
    extracted_angle = data[:, 8:10]
    filtered_data_bandpass = butter_bandpass_filter(extracted_data, 20, 450, 2000)
    filtered_data_notch = butter_notch_filter(filtered_data_bandpass, 50, 2000)
    rectified_signal = full_wave_rectification(filtered_data_notch)
    rectified_signal1 = butter_low_filter(rectified_signal, 2000, 2)
    smoothed_angle = butterworth_filter(extracted_angle, 5, 2, 2000)
    return rectified_signal1, smoothed_angle


def process_data_with_reference_norm(data, reference_data):
    emg, angle = process_data_without_norm(data)
    ref_emg, ref_angle = process_data_without_norm(reference_data)
    scaler_emg = MinMaxScaler(feature_range=(0, 1)).fit(ref_emg)
    scaler_angle = MinMaxScaler(feature_range=(0, 1)).fit(ref_angle)
    return scaler_emg.transform(emg), scaler_angle.transform(angle)
