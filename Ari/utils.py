import torch
import os
import librosa
import IPython.display as ipd
import featurization as feat
import numpy as np
import matplotlib.pyplot as plt
import soundfile as sf

def get_candidate_signatures(track_feats, device):
    candidate_signatures = torch.zeros((1, 4, 1, track_feats[0].shape[1])).to(device)
    for i in range(4):
        energy = torch.sum(track_feats[i], dim=1)
        idx = torch.argmax(energy)
        candidate_signatures[0,i,0] = track_feats[i][idx]
    return candidate_signatures

def get_track_feats(root_fn, game, feat_func, device):
    track_feats = []

    for i in range(1, 5):
        fn = os.path.join("data", "Separated Tracks", game, root_fn + str(i) + ".wav")
        x, sr = librosa.load(fn)
        x_device = torch.from_numpy(x).to(device)
        track_feat, _ = feat_func(x_device, sr)

        track_feats.append(track_feat)

    return track_feats

#########################
# get features for tracks
#########################
def get_track_invar_feats(fn, sigma=0.15, dropk=0, blur=True):
    X_feat = get_track_cqt(fn)
    return get_pitch_invariant_features(X_feat, sigma, dropk, blur)

def get_track_cqt(fn, device='cuda'):
    fn = os.path.join("data", fn)
    x, sr = librosa.load(fn, duration=None)
    x_device = torch.from_numpy(x).to(device)
    X_feat, _ = feat.featurization(x_device, sr)
    return X_feat

def get_track_mfcc(fn, device='cuda'):
    fn = os.path.join("data", fn)
    x, sr = librosa.load(fn, duration=None)
    X_feat = librosa.feature.mfcc(y=x, sr=sr)[1:]
    X_feat = torch.from_numpy(X_feat).to(device)
    return X_feat

####################
# for use in models
####################
def get_pitch_invariant_features(x, sigma=0.15, dropk=0, blur=True):
    S = torch.fft.fft(x, dim=-1).abs()
    S = S[...,dropk:]
    if blur:
        k = torch.linspace(0, 1, S.shape[-1], device=S.device)
        S = S * torch.exp(-0.5 * (k / sigma) ** 2)
    return S

# cosine loss between each signature and the mean for the batch
def consistency_loss(S, eps=1e-8):
    mean = S.mean(dim=0)
    mean = mean / (torch.norm(mean, dim=-1, keepdim=True) + eps)
    S = S / (torch.norm(S, dim=-1, keepdim=True) + eps)
    cos = (S * mean).sum(dim=-1)
    loss = 1 - cos.mean()
    return loss

def cons_contr_loss(S, eps=1e-8, lam=1, return_extra=False):
    mean = S.mean(dim=0)
    mean = mean / (torch.norm(mean, dim=-1, keepdim=True) + eps)
    S = S / (torch.norm(S, dim=-1, keepdim=True) + eps)

    cos = torch.einsum("bik,jk->bij", S, mean)
    c = cos.shape[-1]
    eye = torch.eye(c, dtype=torch.bool, device=cos.device)

    pos = cos[:, eye].mean()        # [B, c] diagonal entries
    neg = cos[:, ~eye].mean()       # [B, c*(c-1)] off-diagonal entries

    loss = (1 - pos) + lam * neg


    if return_extra:
        return loss, pos, neg, cos
    return loss

###################
# Plotting
#####################
def plot_spectrograms(features, n_endmembers, title, xtick_formatter, n=10_000, vmin=0, vmax=1.5):

    fig, axs = plt.subplots(np.ceil(n_endmembers / 2).astype(int), 2, figsize=(12, 2 * n_endmembers))
    axs = axs.ravel()
    fig.suptitle(title)

    x_pos = np.arange(0, min(n, features.shape[0])+1, 1)
    y_pos = np.arange(0, features.shape[-1]+1, 1)
    cmap = "viridis"

    for i in range(n_endmembers):
        p = axs[i].pcolormesh(x_pos, y_pos, features[:n,i,:].T.cpu(), cmap=cmap, vmin=vmin, vmax=vmax)
        axs[i].xaxis.set_major_formatter(xtick_formatter)
        fig.colorbar(p)
        axs[i].set_title(f"Track {i}")
        axs[i].set_xlabel("Time (x)")
        axs[i].set_ylabel("Features")
    if n_endmembers % 2 == 1:
        axs[-1].axis("off")
    fig.tight_layout()

def plot_loss_per_track(invar_feats, n_tracks, batch_size=64, loss_fn=consistency_loss):
    fig, ax = plt.subplots(figsize=(10, 6))
    for i in range(n_tracks):
        X = invar_feats[:, i]
        n_windows = X.shape[0] // batch_size
        windows = X[:n_windows * batch_size].view(n_windows, batch_size, -1)
        loss = [loss_fn(windows[i]).cpu() for i in range(n_windows)]
        ax.plot(loss, label=f"Track{i}")
        print(f"Track {i} mean loss: {np.mean(loss)}")
    ax.set_xlabel("Batch")
    ax.set_ylabel("Consistency Loss")
    fig.suptitle("Consistency Loss Per Batch Per Track")
    ax.legend()

def plot_loss(invar_feats, n_tracks, batch_size=64, loss_fn=consistency_loss):
    fig, ax = plt.subplots(figsize=(10, 6))
    n_windows = invar_feats.shape[0] // batch_size
    windows = invar_feats[:n_windows * batch_size].view(n_windows, batch_size, n_tracks, -1)
    loss = [loss_fn(windows[i]).cpu() for i in range(n_windows)]
    print(f"Mean loss: {np.mean(loss)}")
    ax.plot(loss)
    ax.set_xlabel("Batch")
    ax.set_ylabel("Consistency Loss")
    fig.suptitle("Consistency Loss Per Batch")

def plot_BSMask_diagnostics(preds, invar_feats, n_tracks, inv_data, sr, xtick_formatter, write_wav=False):

    recon_tracks = []
    for i in range(preds.shape[1]):
        recon_tracks.append(feat.inv_featurization(preds[:,i,:], *inv_data).cpu())
        ipd.display(ipd.Audio(recon_tracks[i], rate=sr))

        if write_wav:
            sf.write(f"OutputWav/track_{i}.wav", recon_tracks[i], sr)

    plot_spectrograms(preds, n_tracks, "Predicted CQT", xtick_formatter)
    plot_spectrograms(invar_feats, n_tracks, "Invar Feats", xtick_formatter)
    # plot_loss_per_track(invar_feats, n_tracks, batch_size=64)
    plot_loss(invar_feats, n_tracks, batch_size=64, loss_fn=cons_contr_loss)