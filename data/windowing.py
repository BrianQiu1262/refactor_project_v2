
import numpy as np

from data.nmf_features import (
    calculate_frequency_domain_features,
    calculate_time_domain_features,
    calculate_wavelet_features,
    nmf_window,
)


def generate_nmf_sliding_windows(data, window_size, hop_size, nmf_rank):
    emg_data = data[:, :8]
    target_data = data[:, -2:]

    windows_h_t = []
    windows_w = []
    windows_targets = []
    windows_emg = []
    vaf_values = []
    decomposition_times = []

    for i in range(0, emg_data.shape[0] - window_size + 1, hop_size):
        window_input = emg_data[i:i + window_size, :]
        w, h, _, vaf, dt = nmf_window(window_input, nmf_rank)
        _ = calculate_time_domain_features(window_input)
        _ = calculate_wavelet_features(window_input)
        _ = calculate_frequency_domain_features(window_input, 2000)

        target = target_data[i + window_size - 1:i + window_size, :]
        windows_h_t.append(h.T)
        windows_w.append(w)
        windows_targets.append(target)
        windows_emg.append(window_input)
        vaf_values.append(vaf)
        decomposition_times.append(dt)

    return {
        "nmf_h_t": np.array(windows_h_t),
        "nmf_w": np.array(windows_w),
        "targets": np.array(windows_targets),
        "raw_emg": np.array(windows_emg),
        "mean_vaf": float(np.mean(vaf_values)),
        "mean_decomposition_time": float(np.mean(decomposition_times)),
    }
