# -*- coding: utf-8 -*-

# Commented out IPython magic to ensure Python compatibility.
import gc
import random
import numpy as np
import torch as t
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.init as init
from torch.utils.data import DataLoader, TensorDataset

from tqdm.notebook import tqdm, trange




"""##Convolutional passed to a linear AE"""

def generateTheta(L, ldim):
    # --------------------------------------------------------------------------------------
    # Generate random slices of the unit sphere in R^ldim.
    #
    # Inputs:  L    = number of slices
    #          ldim = dimension of the space
    #
    # Outputs: L random slices of the unit sphere in R^ldim, numpy array with shape (L,ldim)
    #
    # Original from: https://github.com/skolouri/swae
    # --------------------------------------------------------------------------------------

    # Original version:
    # theta = [w / np.sqrt((w ** 2).sum()) for w in np.random.normal(size=(L, ldim))]
    # return np.asarray(theta)  # Shape (L,ldim)

    theta = np.random.normal(size=(L, ldim))
    return theta / np.sqrt(np.sum(theta ** 2, axis=1))[:, np.newaxis]  # Shape (L,ldim)


def sliced_wd(X: torch.Tensor, Y: torch.Tensor, nSlices: int, p=2):
    # --------------------------------------------------------------------------------------
    # Compute (approximately) the sliced Wasserstein distance between two distributions p_x
    # and p_y, using samples X and Y from the two distributions.
    #
    # Inputs:  X       = Sample from distribution 1, torch Tensor of size batch_size x ldim
    #          Y       = Sample from distribution 2, torch Tensor of size batch_size x ldim
    #          nSlices = Number of projections (slices) for calculating the Sliced
    #                    Wasserstein distance (SWD)
    #          p       = L_p norm used in defining Sliced-p-Wasserstein distance; default p=2
    #
    # Outputs: Average Sliced-p-Wasserstein distance
    #
    # Original from: https://github.com/skolouri/swae
    # --------------------------------------------------------------------------------------
    batch_size = X.size(0)

    # Make sure same batchsize
    assert (batch_size == Y.size(0))

    # dimensionality of the distribution
    ldim = X.size(1)

    # -- Generate random slices --#
    # shape is (nSlices, ldim)
    theta = generateTheta(nSlices, ldim)  # np array
    thetaT = torch.from_numpy(theta.transpose())  # shape (ldim, nSlices)
    thetaT = thetaT.to(dtype=X.dtype, device=X.device)

    # -- Project X onto theta, X dot thetaT, resulting shape = (batch_size,nSlices) --#
    projX = torch.mm(X, thetaT)  # (batch_size,ldim) dot (ldim,nSlices)

    # -- Project Y onto theta --#
    projY = torch.mm(Y, thetaT)

    # -- Calculate Sliced Wasserstein Distance --#
    # Sort projX and projY in ascending order
    # Meaning sort each column such that, for a given column,
    # the values in each row get larger or stay the same as
    # the row number increases
    projX_sort, _ = torch.sort(projX, dim=0)
    projY_sort, _ = torch.sort(projY, dim=0)

    # Compute || ||_p^p distance between projX_sort and projY_sort
    assert p in (1, 2), 'Not supported!'
    diff = projY_sort - projX_sort
    if p == 1:
        W_p = diff.abs()
    else:
        W_p = diff ** 2  # shape (batch_size, nSlices)

    # Average over nSlices and batch_size which reduces to a single number
    return torch.mean(W_p)


def latent_loss(Z: torch.Tensor, Ztilde: torch.Tensor, nSlices: int, p=2):
    # --------------------------------------------------------------------------------------
    # Calculates the latent loss (SWD) for training an SWAE model
    #
    # Inputs:  Z       = Sample from the true prior distribution, torch Tensor of size
    #                    batch_size x ldim
    #          Ztilde  = Sample from the learned distribution, torch Tensor of size
    #                    batch_size x ldim
    #          nSlices = Number of projections (slices) for calculating the Sliced
    #                    Wasserstein distance (SWD)
    #          p       = L_p norm used in defining Sliced-p-Wasserstein distance; default p=2
    #
    # Outputs: Average Sliced-p-Wasserstein distance
    # --------------------------------------------------------------------------------------

    return sliced_wd(Z, Ztilde, nSlices, p)

def data_loss(X: torch.Tensor, Xtilde: torch.Tensor, p=2):
    # --------------------------------------------------------------------------------------
    # Calculates the data loss (MSE) for training an SWAE model
    #
    # Inputs:  X       = Sample from the true data distribution, torch Tensor of size
    #                    batch_size x ldim
    #          Xtilde  = Sample from the learned distribution, torch Tensor of size
    #                    batch_size x ldim
    #          p       = L_p norm used in defining Sliced-p-Wasserstein distance; default p=2
    #
    # Outputs: Average loss
    #
    # Original from: https://github.com/skolouri/swae
    # --------------------------------------------------------------------------------------
    if p == 1:
        dist = (X - Xtilde).abs()
    elif p == 2:
        dist = (X - Xtilde) ** 2
    else:
        raise NotImplementedError
    return torch.mean(dist)


"""## Mixed AE with linear and convolutional"""

act_fn = t.relu

class AE_mixed(nn.Module):
    def __init__(self, input_size=1034, latent_size=2, n_layers=3):
        super().__init__()

        factor = 10**(np.log10(input_size/latent_size)/n_layers)

        layer_sizes = [input_size]
        for i in range(n_layers-1):
            layer_sizes.append(int(layer_sizes[-1]/factor))
        layer_sizes.append(latent_size)

        encoder_layers = []
        decoder_layers = []


        encoder_layers.append(nn.Conv1d(1, 1, 3, stride=1, padding=0))
        layer_sizes[0] = layer_sizes[0] - 2

        for i in range(n_layers):

            encoder_layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            init.xavier_uniform_(encoder_layers[-1].weight)  # Apply Xavier initialization
            #init.kaiming_uniform_(encoder_layers[-1].weight, mode='fan_in', nonlinearity='relu')  # Apply Kaiming initialization
            #encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.LeakyReLU(0.2))  # Use LeakyReLU with slope 0.2

            decoder_layers.append(nn.Linear(layer_sizes[-(i+1)], layer_sizes[-(i+2)]))
            init.xavier_uniform_(decoder_layers[-1].weight)  # Apply Xavier
            #init.kaiming_uniform_(decoder_layers[-1].weight, mode='fan_in', nonlinearity='relu')  # Apply Kaiming initialization
            #decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.LeakyReLU(0.2))  # Use LeakyReLU with slope 0.2



        decoder_layers.append(nn.ConvTranspose1d(1, 1, 3, stride=1, padding=0))
        self.encoder = nn.Sequential(*tuple(encoder_layers))
        self.decoder = nn.Sequential(*tuple(decoder_layers))

        # Initialize weights using orthogonal initialization
        #self.apply(self.orthogonal_init)

    def orthogonal_init(self, module):
        if isinstance(module, nn.Conv1d) or isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight)

    def encode(self, features):
        return self.encoder(features)

    def decode(self, code):
        return self.decoder(code)

    def forward(self, features):
        code = self.encode(features.unsqueeze(1))
        reconstructed = self.decode(code)
        return reconstructed.squeeze(1)

