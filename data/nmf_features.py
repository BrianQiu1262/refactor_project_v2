
import time
import numpy as np
import pywt
from scipy.signal import welch
from sklearn.decomposition import NMF


def calculate_vaf(original_data, predicted_data):
    total_variance = np.sum(np.square(original_data - np.mean(original_data)))
    prediction_error = np.sum(np.square(original_data - predicted_data))
    return (total_variance - prediction_error) / total_variance * 100


def calculate_time_domain_features(data):
    rms = np.sqrt(np.mean(data ** 2, axis=0))
    mav = np.mean(np.abs(data), axis=0)
    iemg = np.sum(np.abs(data), axis=0)
    return rms, mav, iemg


def calculate_frequency_domain_features(data, fs=2000):
    f, pxx = welch(data, fs=fs, axis=0)
    peak_frequency = f[np.argmax(pxx, axis=0)]
    f_expanded = f[:, np.newaxis]
    mean_frequency = np.sum(f_expanded * pxx, axis=0) / np.sum(pxx, axis=0)
    return pxx, peak_frequency, mean_frequency


def calculate_wavelet_features(data, wavelet='db4', level=1):
    n_channels = data.shape[1]
    coeffs = []
    energy = []
    for i in range(n_channels):
        c = pywt.wavedec(data[:, i], wavelet, level=level)
        coeffs.append(c)
        c_energy = [np.sum(np.square(c[j])) for j in range(len(c))]
        energy.append(c_energy)
    mean_energy = np.mean(energy, axis=0)
    return coeffs, np.array(energy), mean_energy


def nmf_window(window_input, nmf_rank, solver='mu', init='random', random_state=1):
    start_time = time.time()
    model = NMF(n_components=nmf_rank, solver=solver, init=init, random_state=random_state)
    w = model.fit_transform(window_input)
    h = model.components_
    recon = np.dot(w, h)
    vaf = calculate_vaf(window_input, recon)
    dt = time.time() - start_time
    return w, h, recon, vaf, dt
