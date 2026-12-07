"""Network modules for pytorch models.

Functions
---------
conv_couplet(in_channels, out_channels, act_fun, *args, **kwargs)
dense_lazy_couplet(out_features, act_fun, *args, **kwargs)
conv_block(in_channels, out_channels, act_fun, kernel_size)
dense_block(out_features, act_fun)


Classes
---------
RescaleLayer()
TorchModel(base.base_model.BaseModel)

"""

import torch
import numpy as np
from base.base_model import BaseModel

# https://github.com/FrancescoSaverioZuppichini/Pytorch-how-and-when-to-use-Module-Sequential-ModuleList-and-ModuleDict


def conv_couplet(in_channels, out_channels, act_fun, *args, **kwargs):
    return torch.nn.Sequential(
        torch.nn.Conv2d(in_channels, out_channels, *args, **kwargs),
        getattr(torch.nn, act_fun)(),
        torch.nn.MaxPool2d(kernel_size=(2, 2), ceil_mode=True),
    )


def dense_lazy_couplet(out_features, act_fun, *args, **kwargs):
    return torch.nn.Sequential(
        torch.nn.LazyLinear(out_features=out_features, bias=True),
        getattr(torch.nn, act_fun)(),
    )


def dense_couplet(in_features, out_features, act_fun, *args, **kwargs):
    return torch.nn.Sequential(
        torch.nn.Linear(in_features=in_features, out_features=out_features, bias=True),
        getattr(torch.nn, act_fun)(),
    )

def dense_dropout_couplet(in_features, out_features, act_fun, p_zero, *args, **kwargs):
    return torch.nn.Sequential(
        torch.nn.Linear(in_features=in_features, out_features=out_features, bias=True),
        getattr(torch.nn, act_fun)(),  # Activation function
        torch.nn.Dropout(p=p_zero),  # Dropout is applied AFTER the Linear layer, so we can tune weights AND biases

    )
def dense_lazy_dropout_couplet(in_features, out_features, act_fun, p_zero, *args, **kwargs):
    return torch.nn.Sequential(
        torch.nn.LazyLinear(in_features=in_features, out_features=out_features, bias=True),
        getattr(torch.nn, act_fun)(),  # Activation function
        torch.nn.Dropout(p=p_zero),  # Dropout is applied AFTER the Linear layer, so we can tune weights AND biases

    )


def conv_block(in_channels, out_channels, act_fun, kernel_size):
    block = [
        conv_couplet(in_channels, out_channels, act_fun, kernel_size, padding="same")
        for in_channels, out_channels, act_fun, kernel_size in zip(
            [*in_channels],
            [*out_channels],
            [*act_fun],
            [*kernel_size],
        )
    ]
    return torch.nn.Sequential(*block)


def dense_block(out_features, act_fun, in_features=None):
    if in_features is None:
        block = [
            dense_lazy_couplet(out_channels, act_fun)
            for out_channels, act_fun in zip([*out_features], [*act_fun])
        ]
        return torch.nn.Sequential(*block)
    else:
        block = [
            dense_couplet(in_features, out_features, act_fun)
            for in_features, out_features, act_fun in zip(
                [*in_features], [*out_features], [*act_fun]
            )
        ]
        return torch.nn.Sequential(*block)

def dense_dropout_block(out_features, act_fun, p_zero, in_features=None):
    if in_features is None:
        block = [
            dense_lazy_dropout_couplet(out_channels, act_fun, p_zero)
            for out_channels, act_fun, p_zero in zip([*out_features], [*act_fun], [*p_zero])
        ]
        return torch.nn.Sequential(*block)
    else:
        block = [
            dense_dropout_couplet(in_features, out_features, act_fun, p_zero)
            for in_features, out_features, act_fun, p_zero in zip([*in_features],[*out_features], [*act_fun], [*p_zero])
        ]
        return torch.nn.Sequential(*block)


class RescaleLayer:
    def __init__(self, scale, offset):
        self.offset = offset
        self.scale = scale

    def __call__(self, x):
        x = torch.multiply(x, self.scale)
        x = torch.add(x, self.offset)
        return x


class TorchModel(BaseModel):
    #the __init__ function defines the model instance
    def __init__(self, config, target_mean=None, target_std=None, target_len = None):
        super().__init__()

        self.config = config

        #if these asserts are passed, the code moves right along
        # these check for errors in the config file 

        #check the conv block config
        assert (
            len(self.config["cnn_act"])
            == len(self.config["kernel_size_lowres"])
            == len(self.config["kernel_size_highres"])
            == len(self.config["filters"])
        )
        #check the dense block
        assert len(self.config["hiddens_block"]) == len(
            self.config["hiddens_block_act"]
        )

        if target_mean is None:
            self.target_mean = torch.tensor(0.0).to('cuda')
        else:
            self.target_mean = torch.tensor(target_mean).to('cuda')

        if target_std is None:
            self.target_std = torch.tensor(1.0).to('cuda')
        else:
            self.target_std = torch.tensor(target_std).to('cuda')

        if target_len is None:
            self.target_len = torch.tensor(0.0).to('cuda')
        else:
            self.target_len = torch.tensor(target_len).to('cuda')

        # Longitude padding, so only pad the left and right of the matrix
        self.pad_lons = torch.nn.CircularPad2d(config["circular_padding"])

        # CNN block LOW RES
        self.conv_block_lowres = conv_block(
            [config["n_inputchannel"][0], *config["filters"][:-1]],
            [*config["filters"]], 
            [*config["cnn_act"]],
            [*config["kernel_size_lowres"]],
        )

        # CNN block HIGH RES
        self.conv_block_highres = conv_block(
            [config["n_inputchannel"][1], *config["filters"][:-1]],
            [*config["filters"]], 
            [*config["cnn_act"]],
            [*config["kernel_size_highres"]],
        )

        
        # Flat layer
        self.flat = torch.nn.Flatten(start_dim=1)
        
        # Dense blocks
        self.denseblock_mu = dense_dropout_block(
            config["hiddens_block"],
            config["hiddens_block_act"],
            config["hiddens_block_p"],

            in_features=config["hiddens_block_in"],
        )
        self.denseblock_sigma = dense_dropout_block(
            config["hiddens_block"],
            config["hiddens_block_act"],
            config["hiddens_block_p"],
            in_features=config["hiddens_block_in"],
        )
        self.denseblock_gamma = dense_dropout_block(
            config["hiddens_block"],
            config["hiddens_block_act"],
            config["hiddens_block_p"],
            in_features=config["hiddens_block_in"],
        )
        self.denseblock_tau = dense_dropout_block(
            config["hiddens_block"],
            config["hiddens_block_act"],
            config["hiddens_block_p"],
            in_features=config["hiddens_block_in"],
        )

        # Final dense layer
        self.finaldense_mu = dense_couplet(
            out_features=config["hiddens_final"],
            act_fun=config["hiddens_final_act"],
            in_features=config["hiddens_final_in"],
        )
        self.finaldense_sigma = dense_couplet(
            out_features=config["hiddens_final"],
            act_fun=config["hiddens_final_act"],
            in_features=config["hiddens_final_in"],
        )
        self.finaldense_gamma = dense_couplet(
            out_features=config["hiddens_final"],
            act_fun=config["hiddens_final_act"],
            in_features=config["hiddens_final_in"],
        )
        self.finaldense_tau = dense_couplet(
            out_features=config["hiddens_final"],
            act_fun=config["hiddens_final_act"],
            in_features=config["hiddens_final_in"],
        )

        # Rescaling layers
        self.rescale_mu = RescaleLayer(self.target_std, self.target_mean) #put in physical units to make sure the NN is standardis
        self.rescale_sigma = RescaleLayer(torch.tensor(1.0), torch.log(self.target_std)) #put in physical units, have the network predict the LOG
        self.rescale_tau = RescaleLayer(torch.tensor(0.0), torch.tensor(1.0)) #not in physical units, force tau to not be learned, be one no matter what
        #don't need to rescale gamma

        # Output layers
        self.output_mu = torch.nn.Linear(
            in_features=config["hiddens_final"], out_features=self.target_len, bias=True
        )
        self.output_sigma = torch.nn.Linear(
            in_features=config["hiddens_final"], out_features=self.target_len, bias=True
        )
        self.output_gamma = torch.nn.Linear(
            in_features=config["hiddens_final"], out_features=self.target_len, bias=True
        )
        self.output_tau = torch.nn.Linear(
            in_features=config["hiddens_final"], out_features=self.target_len, bias=True
        )
        

    def forward(self, x_lowres, x_highres):

        #Convolution block for the LOW RES Data
        x_lowres = self.pad_lons(x_lowres)
        x_lowres = self.conv_block_lowres(x_lowres)
        x_lowres = self.flat(x_lowres)

        # Convolution block for the HIGH RES Data
        x_highres = self.pad_lons(x_highres)
        x_highres = self.conv_block_highres(x_highres)
        x_highres = self.flat(x_highres)

        x_to_dense = torch.cat((x_highres, x_lowres), dim=-1)
        
        # build mu_layers
        x_mu = self.denseblock_mu(x_to_dense)
        x_mu = self.finaldense_mu(x_mu)
        mu_out = self.output_mu(x_mu)

        # build sigma_layers
        x_sigma = self.denseblock_sigma(x_to_dense)
        x_sigma = self.finaldense_sigma(x_sigma)
        sigma_out = self.output_sigma(x_sigma)

        # build gamma_layers
        x_gamma = self.denseblock_gamma(x_to_dense)
        x_gamma = self.finaldense_gamma(x_gamma)
        gamma_out = self.output_gamma(x_gamma)

        # build tau_layers 
        x_tau = self.denseblock_tau(x_to_dense)
        x_tau = self.finaldense_tau(x_tau)
        tau_out = self.output_tau(x_tau)

        # rescaling layers, teach the model to predict standardized/transformed data AND predict real units. Need standardzed units to make the optimization happy. 
        mu_out = self.rescale_mu(mu_out) #physical units
        sigma_out = self.rescale_sigma(sigma_out) #log(physical units)
        sigma_out = torch.exp(sigma_out) #makes it positive (>0)
        tau_out = self.rescale_tau(tau_out) #FORCE tau to be 1. If we need a TAU, need to make it look liek SIGMA
        #gamma is unitless, so we just use the value predicted by the network

        # final output, concatenate parameters together
        #x = torch.cat((mu_out, sigma_out, gamma_out, tau_out), dim=-1) # we will use 3 to start, add in a tau if the tail is weird. for hurricane problem (+ skew), Libby didn't need Tau
        x = torch.stack((mu_out, sigma_out, gamma_out, tau_out), dim=-1) # we will use 3 to start, add in a tau if the tail is weird. for hurricane problem (+ skew), Libby didn't need Tau

        return x
        

    def predict(self, dataset=None, dataloader=None, batch_size=128, device=torch.device("cuda")):

        if (dataset is None) & (dataloader is None):
            raise ValueError("both dataset and dataloader cannot be done.")

        if (dataset is not None) & (dataloader is not None):
            raise ValueError("dataset and dataloader cannot both be defined. choose one.")

        if dataset is not None:
            dataloader = torch.utils.data.DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
            )

        self.to(device)
        self.eval()
        with torch.inference_mode():

            output = None
            for batch_idx, (data, target) in enumerate(dataloader):
                input, input_unit, target = (
                    data[0].to(device),
                    data[1].to(device),
                    target.to(device),
                )

                out = self(input, input_unit).cpu().numpy()
                if output is None:
                    output = out
                else:
                    output = np.concatenate((output, out), axis=0)

        return output