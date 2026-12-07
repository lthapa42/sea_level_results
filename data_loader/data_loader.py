"""Data loader modules.

Classes
---------
CustomData(torch.utils.data.Dataset)

"""

from torch.utils.data import Dataset
import torch
import numpy as np
import pickle
import dask
import xarray as xr


class CustomData(torch.utils.data.Dataset):
    """
    Custom dataset for data in dictionaries.
    """

    def __init__(self, fnames_lowres, fnames_highres, fnames_target):
        input_lowres = xr.open_mfdataset(fnames_lowres).compute()
        input_highres = xr.open_mfdataset(fnames_highres).compute()
        target = xr.open_mfdataset(fnames_target).compute()

        #LOWRES DATA
        varnames_lowres = list(input_lowres.keys())
        feat_lowres = xr.concat([input_lowres[var] for var in varnames_lowres], 
                 dim='channel').to_dataset(name="all_lowres")

        #HIGHRES DATA
        varnames_highres = list(input_highres.keys())
        feat_highres = xr.concat([input_highres[var] for var in varnames_highres], 
                 dim='channel').to_dataset(name="all_highres")
        
        #TARGET DATA
        varnames_target = list(target.keys())
        labels = xr.concat([target[var] for var in varnames_target[0:1]], #only grabs the numbers, not the features and labels
                 dim='channel').to_dataset(name="all_target")

        self.input_lowres = np.moveaxis(feat_lowres["all_lowres"].values, 1, 0)
        self.input_highres = np.moveaxis(feat_highres["all_highres"].values, 1, 0)
        self.target = np.moveaxis(labels["all_target"].values, 1, 0)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, idx):

        input_lowres = self.input_lowres[idx, ...]
        input_highres = self.input_highres[idx,...]

        target = self.target[idx,0,...]

        return (
            [
                torch.tensor(input_lowres, dtype=torch.float32),
                torch.tensor(input_highres, dtype=torch.float32),
            ],
            torch.tensor(target, dtype=torch.float32),
        )
