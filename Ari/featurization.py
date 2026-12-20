import numpy as np
import torch
import librosa
from sklearn.decomposition import PCA
from cqt_nsgt_pytorch import CQT_nsgt

#####################################################
# 1. cqt
# 2. separate magnitude and phase
# 3. (standardize)
#####################################################
def featurization(x, sr, standardize=False):
        numocts   = 8          # number of octaves (fmin = Nyquist / 2**numocts)
        binsoct   = 32         # bins per octave (int, or a list of length numocts)
        fs        = sr
        audio_len = len(x)     # maximum input length

        if x.dim() == 1:
            x = x[None, None, :]

        cqt = CQT_nsgt(numocts, binsoct, mode="matrix_complete",
                    fs=fs, audio_len=audio_len, device=x.device, dtype=torch.float32, verbose=False)
        X = cqt.fwd(x)[0,0]

        # separate magnitude and phase
        X_mag = torch.abs(X).T
        X_phase = torch.angle(X)

        # remove DC and Nyquist bands, but save for invertibility
        dc, nyquist, X_rest = X_mag[:,0], X_mag[:,-1], X_mag[:,1:-1]

        # standardize
        if standardize:
            mean, sd = torch.mean(X_rest, dim=0), torch.std(X_rest, dim=0) + 1e-8
            X_std = (X_rest - mean) / sd
        else:
            mean, sd = 0, 0
            X_std = X_rest

        return X_std, (cqt, mean, sd, dc, nyquist, X_phase, standardize)

def inv_featurization(x, cqt, mean, sd, dc, nyquist, X_phase, standardize):
    if standardize:
        x = x * sd + mean
    x = torch.concatenate([dc[..., None], x, nyquist[..., None]], dim=1).T
    x = x * torch.exp(1j * X_phase)
    x = x[None, None, :]
    return cqt.bwd(x)[0,0]

#####################################################
# 1. cqt
# 2. separate channels for real and img 
# 4. standardize features
#####################################################
def featurization2(x, sr):
    numocts   = 8          # number of octaves (fmin = Nyquist / 2**numocts)
    binsoct   = 32         # bins per octave (int, or a list of length numocts)
    fs        = sr
    audio_len = len(x)     # maximum input length

    if x.dim() == 1:
        x = x[None, None, :]

    cqt = CQT_nsgt(numocts, binsoct, mode="matrix_complete",
                fs=fs, audio_len=audio_len, device=x.device, dtype=torch.float32, verbose=False)
    X = cqt.fwd(x)[0,0]
    X_real_img = torch.concatenate([np.real(X), np.imag(X)], axis=0).T

    # remove DC and Nyquist bands, but save for invertibility
    dc, nyquist, X_rest = X_real_img[:,0], X_real_img[:,-1], X_real_img[:,1:-1]
    mean, sd = torch.mean(X_rest, dim=0), torch.std(X_rest, dim=0) + 1e-8
    X_std = (X_rest - mean) / sd

    return X_std, (cqt, mean, sd, dc, nyquist)

def inv_featurization2(x, cqt, mean, sd, dc, nyquist):
    x = x * sd + mean
    x = torch.concatenate([dc[..., None], x, nyquist[..., None]], dim=1)
    n_feats = x.shape[1] // 2
    x = x[:,:n_feats] + x[:,n_feats:] * 1j
    x = x.T
    x = x[None, None, :]
    return cqt.bwd(x)[0,0]

#####################################################
# 1. stft
# 2. separate channels for real and img 
# 3. pca 
# 4. standardize features
#####################################################
def featurization1(x, n_components=256):
    x_np = x.cpu().numpy()
    X = librosa.stft(x_np)
    X_real_img = np.concatenate([np.real(X), np.imag(X)], axis=0).T
    pca = PCA(n_components)
    X_pca = pca.fit_transform(X_real_img)
    mean, sd = np.mean(X_pca, axis=0), np.std(X_pca, axis=0) + 1e-8
    X_pca = (X_pca - mean) / sd
    X_pca = torch.from_numpy(X_pca).to(x.device)

    return X_pca, (pca, mean, sd)

def inv_featurization1(X_pca, pca, mean, sd):
    X_pca_np = X_pca.cpu().numpy() * sd + mean
    X_real_img_recon = pca.inverse_transform(X_pca_np)
    X_recon = X_real_img_recon[:,:1025] + X_real_img_recon[:,1025:] * 1j
    return torch.from_numpy(librosa.istft(X_recon.T)).to(X_pca.device)