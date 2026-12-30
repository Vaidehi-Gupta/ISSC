import numpy as np
import cupy as cp
import pandas as pd
import matplotlib.pyplot as plt
import time
from abc import ABC
import gbgpu
from gbgpu.gbgpu import GBGPU
from gbgpu.thirdbody import GBGPUThirdBody
from gbgpu.utils.utility import get_fdot

from lisatools.utils.constants import *
from lisatools.sensitivity import get_sensitivity

from gbgpu.utils.utility import *

from eryn.ensemble import EnsembleSampler
from eryn.state import State
from eryn.prior import ProbDistContainer, uniform_dist
from eryn.utils import TransformContainer, PeriodicContainer

 
MC_MIN = 0.15
MC_MAX = 1.05
 
def fdot_limits(f0_lo, f0_hi, mc_min=MC_MIN, mc_max=MC_MAX):
    """(fdot_min, fdot_max) for a band, widest-case over the Mc range.
 
    Lower edge: lightest chirp mass at the band's lowest frequency.
    Upper edge: heaviest chirp mass at the band's highest frequency.
    Both fdot and f0 grow monotonically with their arguments, so these are the
    true extremes over the band.
    """
    return (float(get_fdot(f0_lo, Mc=mc_min)),
            float(get_fdot(f0_hi, Mc=mc_max)))

class TemplateSetup(ABC):

    def __init__(self, name, ndim, template_gen, priors, periodic=None, transform_fn=None, use_gpu=True):

        self.name = name
        self.ndim = ndim
        self.use_gpu = use_gpu
        self.template_gen = template_gen
        self.priors = priors
        self.periodic = periodic
        self.transform_fn = transform_fn

class BaseTemplate(TemplateSetup):
    """GB base template. f0 and fdot are sampled on the UNIT CUBE.
 
    ``chunk_number`` is accepted for signature compatibility and ignored: the
    band is supplied per group slot by PriorTransformFn, not baked in here.
    """
 
    def __init__(self, use_gpu):
 
        name = "base"
        template_gen = GBGPU(use_gpu=use_gpu)
 
        priors_in_base = {
            0: uniform_dist(np.log(1e-24), np.log(1e-21)),  # ln amplitude
            1: uniform_dist(0.0, 1.0),                      # f0   (unit cube)
            2: uniform_dist(0.0, 1.0),                      # fdot (unit cube)
            3: uniform_dist(0, 2 * np.pi),                  # phi0
            4: uniform_dist(-1, 1),                         # cos(inc)
            5: uniform_dist(0, np.pi),                      # psi
            6: uniform_dist(0, 2 * np.pi),                  # lambda
            7: uniform_dist(-1, 1),                         # sin(beta)
        }

        priors = {"gb": ProbDistContainer(priors_in_base, use_cupy=use_gpu, return_gpu = use_gpu)}

        # fddot at index 3, and they see PHYSICAL f0/fdot because the sampler
        # state is never stored in the unit cube.
        transform_fn_in = {
            0: (lambda x: np.exp(x)),      # ln(amp) -> amp
            5: (lambda x: np.arccos(x)),   # cos(inc) -> inc
            8: (lambda x: np.arcsin(x)),   # sin(beta) -> beta
        }
        transform_fn_in[(1, 2, 3)] = lambda f0, fdot, fddot: (
            f0,
            fdot,
            11 / 3.0 * fdot ** 2 / f0,
        )
 
        fill_dict = {
            "fill_inds": np.array([3]),
            "ndim_full": 9,
            "fill_values": np.array([0.0]),
        }
        transform_fn = {"gb": TransformContainer(
            parameter_transforms=transform_fn_in, fill_dict=fill_dict)}

        ndim = 8
        periodic = PeriodicContainer(
            {"gb": {3: 2 * np.pi, 5: np.pi, 6: 2 * np.pi}})
 
        super().__init__(name, ndim, template_gen, priors, periodic=periodic,
                         transform_fn=transform_fn, use_gpu=use_gpu)
 

class ThirdBodyTemplate(TemplateSetup):
    def __init__(self, ecc_lim=0.985, use_gpu=True):

        # setup everything specific to the Third Template
        name = "third"
        # f0_min = 9e-5 + 1e-4*0 # i know this is wrong.
        # f0_max = f0_min + 1e-4
        # fdot_min = get_fdot(f0_min, Mc=0.15)
        # fdot_max = get_fdot(f0_max, Mc=1.05) #CONFIRM WITH MICHAEL
        use_gpu = use_gpu
        template_gen = GBGPUThirdBody(use_gpu=use_gpu)

        template_gen.get_ll = template_gen.get_ll_special

        priors_in_third = {
            0: uniform_dist(np.log(1e-24), np.log(1e-21)), # amplitude
            1: uniform_dist(0.0, 1.0),   # f0   (unit cube)
            2: uniform_dist(0.0, 1.0),   # fdot (unit cube)
            3: uniform_dist(0, 2*np.pi), # initial phase phi0
            4: uniform_dist(-1, 1), # cosinc
            5: uniform_dist(0, np.pi), # polarization angle psi
            6: uniform_dist(0, 2*np.pi), # lambda
            7: uniform_dist(-1, 1), # sinbeta
            8: uniform_dist(np.log(1.0), np.log(1e5)), # A2
            9: uniform_dist(0, 2*np.pi), # varpi
            10: uniform_dist(0, ecc_lim), # e2
            11: uniform_dist(np.log(0.05), np.log(50.0)),   # ln P2
            12: uniform_dist(0.0, 1.0),                      # T2 / P2
        }
    
        priors = {"gb": ProbDistContainer(priors_in_third, use_cupy=use_gpu, return_gpu=use_gpu)}
        
        transform_fn_in = {
            0: (lambda x: np.exp(x)),  # ln(amp) -> amp
            # 1: (lambda x: x * 1e-3),  # ms -> s (f0)
            5: (lambda x: np.arccos(x)), # cos(inc) -> inc
            8: (lambda x: np.arcsin(x)), # sin(beta) -> beta
            9: (lambda x: np.exp(x)),   # ln(A2) -> A2
            12: (lambda x: np.exp(x)),  # ln(P2) -> P2
            (12, 13): lambda P2, T2: (P2, T2 * P2),  # T2 / P2 -> T2
        }
        
        transform_fn_in[(1, 2, 3)] = lambda f0, fdot, fddot: (
            f0,
            fdot,
            11 / 3.0 * fdot ** 2 / f0,
        )

        fill_dict = {
            "fill_inds": np.array([3]),
            "ndim_full": 14,
            "fill_values": np.array([0.0]),
        }
        
        transform_fn = {"gb": 
            TransformContainer(
                parameter_transforms=transform_fn_in, fill_dict=fill_dict
            )
        }

        periodic = PeriodicContainer({"gb": {3: 2 * np.pi, 5: np.pi, 6: 2 * np.pi, 9: 2 * np.pi, 12: 1.0}})

        ndim=13
        super().__init__(name, ndim, template_gen, priors, periodic=periodic, transform_fn=transform_fn, use_gpu=use_gpu)


class PriorTransformFn:
    """Per-group f0 / fdot limits against one shared unit-cube prior.
 
    Constructed with ARRAYS of length ngroups, not scalars. search_3 rewrites
    those arrays slot by slot at the top of every batch and this object reads
    them by reference, which is what lets one prior serve many chunks.
 
    Fixes relative to the previous version in this file:
      * both methods take ``groups_running`` -- ParaEnsembleSampler always
        passes it, so the old 1-argument signatures raised TypeError;
      * f0 was indexed ``coords[:, :, 1]`` (3 indices) while fdot used
        ``coords[:, :, :, 2]`` (4). coords is
        (ngroups, ntemps, nwalkers, ndim), so the f0 line was wrong;
      * added transform_from_prior_basis, needed to turn unit-cube prior draws
        back into physical starting coordinates.
 
    Sampled-basis column layout (ndim=8): 0 ln A, 1 f0, 2 fdot, 3 phi0,
    4 cos(inc), 5 psi, 6 lambda, 7 sin(beta).
    """
 
    I_F0 = 1
    I_FDOT = 2
 
    def __init__(self, f_min, f_max, fdot_min, fdot_max):
        self.f_min = f_min
        self.f_max = f_max
        self.fdot_min = fdot_min
        self.fdot_max = fdot_max

    @staticmethod
    def _as(xp, arr):
        """Move arr to xp's device. cupy -> numpy needs .get(); everything
        else is an asarray."""
        if xp is np and isinstance(arr, cp.ndarray):
            return arr.get()
        return xp.asarray(arr)
    
    def _slices(self, groups_running, n):
        """Resolve groups_running to an index array over the group axis."""
        if groups_running is None:
            return slice(None)
        return groups_running
 
    def adjust_logp(self, logp, groups_running=None):
        """Add the per-group uniform log-densities for f0 and fdot.
 
        The shared prior returns log(1) = 0 over the unit cube, so the real
        normalisation -- which differs per group because bands differ in width
        -- is restored here. Without it, a narrow band and a wide band would be
        scored identically and the sampler would be comparing inconsistent
        densities across slots.
        """
        idx = self._slices(groups_running, logp.shape[0])
        xp = cp.get_array_module(logp)

        f_width = self._as(xp, self.f_max[idx] - self.f_min[idx])
        fdot_width = self._as(xp, self.fdot_max[idx] - self.fdot_min[idx])

        logp[:] += xp.log(1.0 / f_width)[:, None, None]
        logp[:] += xp.log(1.0 / fdot_width)[:, None, None]
        return logp
 
    def transform_to_prior_basis(self, coords, groups_running=None):
        """Physical -> unit cube, in place, per group.
 
        coords: (ngroups, ntemps, nwalkers, ndim). Only columns I_F0 and
        I_FDOT are touched; every other parameter stays in its physical basis
        and is scored by its own prior unchanged.
        """
        idx = self._slices(groups_running, coords.shape[0])
 
        f_lo = self.f_min[idx][:, None, None]
        f_hi = self.f_max[idx][:, None, None]
        coords[:, :, :, self.I_F0] = (
            (coords[:, :, :, self.I_F0] - f_lo) / (f_hi - f_lo)
        )
 
        fd_lo = self.fdot_min[idx][:, None, None]
        fd_hi = self.fdot_max[idx][:, None, None]
        coords[:, :, :, self.I_FDOT] = (
            (coords[:, :, :, self.I_FDOT] - fd_lo) / (fd_hi - fd_lo)
        )
        return
 
    def transform_from_prior_basis(self, coords, groups_running=None):
        """Unit cube -> physical, in place, per group. Inverse of the above.
 
        Used to convert prior draws (which come out on [0, 1] for f0/fdot)
        into physical starting coordinates for the sampler state.
        """
        idx = self._slices(groups_running, coords.shape[0])
 
        f_lo = self.f_min[idx][:, None, None]
        f_hi = self.f_max[idx][:, None, None]
        coords[:, :, :, self.I_F0] = (
            coords[:, :, :, self.I_F0] * (f_hi - f_lo) + f_lo
        )
 
        fd_lo = self.fdot_min[idx][:, None, None]
        fd_hi = self.fdot_max[idx][:, None, None]
        coords[:, :, :, self.I_FDOT] = (
            coords[:, :, :, self.I_FDOT] * (fd_hi - fd_lo) + fd_lo
        )
        return
 

class LogLikeFn():
    def __init__(self, gb, data, psd, start_freq, df, transform_fn, N_vals, data_length, d_d_all, **waveform_kwargs):
        self.data, self.psd, self.start_freq, self.df = data, psd, start_freq, df
        self.transform_fn = transform_fn
        self.N_vals = N_vals
        self.gb = gb
        self.waveform_kwargs = dict(waveform_kwargs)
        self.waveform_kwargs.pop("N", None)
        self.waveform_kwargs.pop("Nobs", None)
        self.d_d_all = d_d_all
        self.data_length = data_length
        self.ndim_full = transform_fn["gb"].fill_dict["ndim_full"]

    def __call__(self, x, *args, branch_supps=None, **kwargs):
        if branch_supps is None:
            raise ValueError("Branch supps needed.")

        data_index = branch_supps["gb"]["data_inds"]
        x_in = self.transform_fn["gb"].both_transforms(x, xp=cp, copy=True)

        # per-WALKER N, not per-group: data_index maps each walker to its slot.
        N = self.N_vals[data_index]

        assert data_index.dtype == np.int32

        self.gb.d_d = self.d_d_all[data_index]

        if "N" in self.waveform_kwargs:
            self.waveform_kwargs.pop("N")

        ll = self.gb.get_ll(
            x_in.get(), self.data, self.psd,
            data_index=data_index, data_length=self.data_length,
            noise_index=data_index, start_freq_ind=self.start_freq,
            N=N, **self.waveform_kwargs
        )
        return ll