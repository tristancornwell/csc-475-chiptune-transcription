import torch
from torch import nn
import torchaudio
from tqdm import tqdm
import numpy as np
from torch.utils.data import DataLoader

import utils

class BSMaskNet(nn.Module):
    def __init__(self, input_dim, n_endmembers=4, branch_width=512, norm_type="Batch"):
        super().__init__()
        self.n_endmembers = n_endmembers
        self.input_dim = input_dim
        self.branch_width = branch_width
        self.norm_ref = nn.LayerNorm if norm_type == "Layer" else nn.BatchNorm1d
        self.model = self.build_model()

    def build_model(self):
        modules = [
            nn.Linear(self.input_dim, self.branch_width),
            self.norm_ref(self.branch_width),
            nn.LeakyReLU(),
            
            nn.Linear(self.branch_width, self.branch_width),
            self.norm_ref(self.branch_width),
            nn.LeakyReLU(),
            
            nn.Linear(self.branch_width, self.branch_width),
            self.norm_ref(self.branch_width),
            nn.LeakyReLU(),
            
            nn.Linear(self.branch_width, self.n_endmembers * self.input_dim),
            nn.Unflatten(1, (self.n_endmembers, self.input_dim)),
            nn.Softmax(dim=1),
        ]
        return nn.Sequential(*modules)

    def forward(self, x):
        mask = self.model(x)
        stems = x[:, None, :] * mask
        return stems

    def inference(self, x):
        mask = self.model(x)
        mask = torch.round(mask)
        stems = x[:, None, :] * mask
        return stems

    def train_loop(self, train_X, batch_size, optim, n_epochs,
                   contig_batches=False, contr_weight=0, blur=True):
        mean_losses = [] # per epoch

        self.train() # for batch normalization
        optim.zero_grad()

        if not contig_batches:
            training_dataset = torch.utils.data.TensorDataset(train_X)
            train_dataloader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)

        for epoch in tqdm(range(n_epochs)):
            losses = []

            # remake dataloader each epoch, with different initial offset
            if contig_batches:

                offset = torch.randint(0, batch_size, (1,)).item()
                end_idx = offset + (train_X.shape[0] - offset) // batch_size * batch_size
                chunks = train_X[offset:end_idx].view(-1, batch_size, train_X.shape[1])

                training_dataset = torch.utils.data.TensorDataset(chunks)
                train_dataloader = DataLoader(training_dataset, batch_size=None, shuffle=True)

            for X in train_dataloader:
                X = X[0]
                
                # Compute prediction and loss
                pred = self(X)
                invar_feat = utils.get_pitch_invariant_features(pred, blur=blur)
                loss = utils.cons_contr_loss(invar_feat, lam=contr_weight)
                
                # Backpropagation
                loss.backward()
                optim.step()
                optim.zero_grad()

                losses.append(loss.item())

            # Statistics
            mean_losses.append(np.mean(losses))

        self.eval()
        return mean_losses

class BSNet(nn.Module):
    def __init__(self, input_dim, n_endmembers=4, branch_width=1024,
                 using_mags=False, signatures=None, use_gaussian_shifts=False,
                 norm_type="Batch"):
        super().__init__()
        self.n_endmembers = n_endmembers
        self.input_dim = input_dim
        self.conv_fn = torchaudio.transforms.Convolve(mode="same")
        self.branch_width = branch_width
        self.n_feats = input_dim if using_mags else input_dim // 2
        self.using_mags = using_mags
        self.use_gaussian_shifts = use_gaussian_shifts
        self.norm_ref = nn.LayerNorm if norm_type == "Layer" else nn.BatchNorm1d

        # initialize architecture
        self.encoder = self.get_abundance_encoder()
        self.raw_canonical = self.get_canonical_signature_matrix(signatures)
        self.act = nn.ReLU() # canonical signature activation function
        self.shift_branch = self.get_softmax_shift_branch()

    # weights of matrix are canonical spectral signatures
    def get_canonical_signature_matrix(self, signatures):
        self.n_channels = 1 if self.using_mags else 2
        if signatures:
            return signatures
        else:
            return nn.Parameter(torch.rand(1, self.n_endmembers, self.n_channels, self.n_feats))

    # outputs abundances / amplitudes of each channel
    def get_abundance_encoder(self):
        return nn.Sequential(
            nn.Linear(self.input_dim, 1024),
            self.norm_ref(1024),
            nn.LeakyReLU(),
            
            nn.Linear(1024, 512),
            self.norm_ref(512),
            nn.LeakyReLU(),
            
            nn.Linear(512, 256),
            self.norm_ref(256),
            nn.LeakyReLU(),
            
            nn.Linear(256, 128),
            self.norm_ref(128),
            nn.LeakyReLU(),
            
            nn.Linear(128, self.n_endmembers),
            # self.norm_ref(self.n_endmembers), # comment this one
            nn.ReLU(),
        )

    # outputs vectors that are convolved with spectral signatures
    # idea is that these vectors will be sparse and indicate pitches, and shift the
    # canonical signatures by a corresponding amount (features are in a log space so a
    # consistent shift across the spectrum makes sense)
    def get_softmax_shift_branch(self):
        modules = [
            nn.Linear(self.input_dim, self.branch_width),
            self.norm_ref(self.branch_width),
            nn.LeakyReLU(),
            
            nn.Linear(self.branch_width, self.branch_width),
            self.norm_ref(self.branch_width),
            nn.LeakyReLU(),
            
            nn.Linear(self.branch_width, self.branch_width),
            self.norm_ref(self.branch_width),
            nn.LeakyReLU(),
        ]  

        if self.use_gaussian_shifts:
            modules += [
                nn.Linear(self.branch_width, 2 * self.n_endmembers),
                nn.Sigmoid(),
                nn.Unflatten(1, (self.n_endmembers, 2))
            ]
            self.k = torch.linspace(0, self.n_feats, self.n_feats)[None, :].to('cuda')
        else:
            modules += [ 
                nn.Linear(self.branch_width, self.n_endmembers * self.n_feats),
                # self.norm_ref(self.n_endmembers * self.n_feats), # comment this one
                nn.Unflatten(1, (self.n_endmembers, self.n_feats)),
                nn.Softmax(dim=2),
            ]

        return nn.Sequential(*modules)

    def get_canonical_endmembers(self):
        return self.act(self.raw_canonical)

    def get_endmembers(self, x):
        soft_shifts = self.get_soft_shifts(x).unsqueeze(2)
        endmembers = self.conv_fn(self.get_canonical_endmembers(), soft_shifts).flatten(start_dim=2)
        return endmembers, soft_shifts

    def get_soft_shifts(self, x):
        sbo = self.shift_branch(x) # shift branch output
        if self.use_gaussian_shifts:
            return self.get_gaussian_shift(sbo)
        else:
            return sbo

    def get_gaussian_shift(self, sbo):
        means = sbo[..., 0, None] * self.n_feats
        sds = sbo[..., 1, None]
        
        exponent = -0.5 * ((self.k - means) / sds) ** 2
        coefficient = (1 / (sds * np.sqrt(2 * torch.pi)))
        return coefficient * torch.exp(exponent)

    def forward(self, x, separate_tracks=False):
        abundances = self.encoder(x)
        endmembers, soft_shifts = self.get_endmembers(x)
        formula = "nc,ncs->ncs" if separate_tracks else "nc,ncs->ns"
        return torch.einsum(formula, abundances, endmembers), soft_shifts

    def train_loop(self, train_X, train_y, batch_size, recon_loss_fn, optim, n_epochs, l1_weight=0,
                   entropy_weight=0, consistency_weight=0, separate_tracks=False, contig_batches=False):
        mean_losses = [] # per epoch
        mean_penalties = []

        self.train() # for batch normalization
        optim.zero_grad()

        if not contig_batches:
            train_y = train_y if train_y is not None else train_X
            training_dataset = torch.utils.data.TensorDataset(train_X, train_y)
            train_dataloader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)

        for epoch in tqdm(range(n_epochs)):
            losses = []
            penalties = []

            # remake dataloader each epoch, with different initial offset
            if contig_batches:

                offset = torch.randint(0, batch_size, (1,)).item()
                end_idx = offset + (train_X.shape[0] - offset) // batch_size * batch_size
                chunks = train_X[offset:end_idx].view(-1, batch_size, train_X.shape[1])

                training_dataset = torch.utils.data.TensorDataset(chunks, chunks)
                train_dataloader = DataLoader(training_dataset, batch_size=None, shuffle=True)

            for X, y in train_dataloader:
                
                # Compute prediction and loss
                pred, soft_shifts = self(X, separate_tracks=True)
                if separate_tracks:
                    loss = recon_loss_fn(pred, y)
                else:
                    loss = recon_loss_fn(pred.sum(dim=1), y)

                # Penalties
                loss_with_penalty = loss.clone()
                if l1_weight > 0:
                    l1 = torch.sum(torch.abs(self.raw_canonical))
                    loss_with_penalty += l1_weight * l1
                if entropy_weight > 0:
                    entropy = torch.mean(-soft_shifts * torch.log(soft_shifts + 1e-8))
                    loss_with_penalty += entropy_weight * entropy
                if consistency_weight > 0:
                    S = utils.get_pitch_invariant_features(pred)
                    consistency = utils.consistency_loss(S)
                    loss_with_penalty += consistency_weight * consistency
                
                # Backpropagation
                loss_with_penalty.backward()
                optim.step()
                optim.zero_grad()

                losses.append(loss.item())
                penalties.append(loss_with_penalty.item() - loss.item())

            # Statistics
            mean_losses.append(np.mean(losses))
            mean_penalties.append(np.mean(penalties))

        self.eval()
        return mean_losses, mean_penalties

    
    
    def get_shifts_and_abundances(self, x):
        abundances = self.encoder(x)
        soft_shifts = self.get_soft_shifts(x)
        return soft_shifts, abundances


####################################################
# PGMSU
####################################################
class PGMSU(nn.Module):
    def __init__(self, input_dim, latent_dim, use_vae=False, width=512, channels=4):
        super().__init__()
        self.latent_dim = latent_dim
        self.input_dim = input_dim
        self.channels = channels
        self.use_vae = use_vae
        self.width = width

        if self.use_vae:
            # VAE backbone
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, 8 * latent_dim),
                nn.BatchNorm1d(8 * latent_dim),
                nn.LeakyReLU(),
                
                nn.Linear(8 * latent_dim, 4 * latent_dim),
                nn.BatchNorm1d(4 * latent_dim),
                nn.LeakyReLU(),
                
                nn.Linear(4 * latent_dim, 2 * latent_dim),
                nn.BatchNorm1d(2 * latent_dim),
                nn.LeakyReLU(),
            )

            self.linear_mu = nn.Linear(2 * latent_dim, latent_dim)
            self.linear_logvar = nn.Linear(2 * latent_dim, latent_dim)

            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 2 * latent_dim),
                nn.BatchNorm1d(2 * latent_dim),
                nn.LeakyReLU(),
                
                nn.Linear(2 * latent_dim, 4 * latent_dim),
                nn.BatchNorm1d(4 * latent_dim),
                nn.LeakyReLU(),
                
                nn.Linear(4 * latent_dim, input_dim * channels),
                nn.BatchNorm1d(input_dim * channels),
                # nn.LeakyReLU(),
            )

        # branch
        self.branch = nn.Sequential(
            nn.Linear(input_dim, 4 * latent_dim),
            nn.BatchNorm1d(4 * latent_dim),
            nn.LeakyReLU(),
            
            nn.Linear(4 * latent_dim, 2 * latent_dim),
            nn.BatchNorm1d(2 * latent_dim),
            nn.LeakyReLU(),
            
            nn.Linear(2 * latent_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            nn.LeakyReLU(),
            
            nn.Linear(latent_dim, channels),
            nn.ReLU(channels) # ANC: non-negative (but don't have to sum to 1)
        )

        # MLP backbone (alternative to VAE)
        self.mlp_backbone = nn.Sequential(
            nn.Linear(input_dim, self.width),
            nn.BatchNorm1d(self.width),
            nn.LeakyReLU(),
            
            nn.Linear(self.width, self.width),
            nn.BatchNorm1d(self.width),
            nn.LeakyReLU(),
            
            nn.Linear(self.width, self.width),
            nn.BatchNorm1d(self.width),
            nn.LeakyReLU(),
            
            nn.Linear(self.width, self.width),
            nn.BatchNorm1d(self.width),
            nn.LeakyReLU(),
            
            nn.Linear(self.width, input_dim * channels),
            nn.BatchNorm1d(input_dim * channels),
            
        )

    def encode(self, x):
        x = self.encoder(x)
        return self.linear_mu(x), self.linear_logvar(x)

    def decode(self, x):
        return self.decoder(x)

    def sample(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):

        if self.use_vae:
            mu, logvar = self.encode(x)

            if self.training:
                z = self.sample(mu, logvar)
            else:
                z = mu

            endmembers = self.decode(z).reshape(-1, self.channels, self.input_dim)
        else:
            endmembers = self.mlp_backbone(x).reshape(-1, self.channels, self.input_dim)
        abundances = self.branch(x).unsqueeze(1)
        return torch.bmm(abundances, endmembers).squeeze(1)

    def get_abundances_endmembers(self, x):
        with torch.no_grad():
            mu, _ = self.encode(x)
            endmembers = self.decode(mu).reshape(-1, self.channels, self.input_dim)
            abundances = self.branch(x).unsqueeze(2)
            return abundances, endmembers

    def train_loop(self, dataloader, loss_fn, optim, n_epochs):
        mean_losses = []

        # training mode or batch normalization
        self.train()
        optim.zero_grad()

        for _ in tqdm(range(n_epochs)):
            losses = []

            for X in dataloader:
                
                # Compute prediction and loss
                pred = self(X)
                loss = loss_fn(pred, X)

                # Backpropagation
                loss.backward()
                optim.step()
                optim.zero_grad()

                losses.append(loss.item())

            # statistics
            mean_losses.append(np.mean(losses))

        return mean_losses