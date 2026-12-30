import os
import numpy as np
 
from gbgpu.utils.constants import *


def get_settings(copy_settings_file=False):

    # realization map
    realization_map = {
        2: "s442",
        3: "s352",
        4: "s444",
        5: "s555",
        6: "s633"
    }

    # observation / waveform
    dt = 15.0
    Tobs = 4.0 * YEAR
    Nobs = int(Tobs / dt)
    Tobs = Nobs * dt
    df = 1.0 / Tobs

    if Nobs % 2 == 0:
        Nobs = Nobs
    else:
        Nobs = Nobs + 1

    # oversample MUST equal population_chunker.OVERSAMPLE. The chunker sized
    # every band as 2*N/Tobs using get_N at this oversample; if the search
    # generates waveforms with a different one, the bands stop matching the
    # signals they were built around. At oversample=2, N is 256/512/2048 across
    # the grid -- the top of which is exactly N_CAP.
    waveform_kwargs = dict(
        dt=dt,
        T=Tobs,
        N=None,
        # Nobs=Nobs,
        oversample=2,
        use_c_implementation=True)

    base_string = "trial_2"
    main_dir = "/expanse/lustre/projects/umn131/vgupta1/Stage_2/SearchPipeline/"
    population_directory = [main_dir + f"ChunkedPopulations/Realization_{i}/" for i in range(2, 7)][0:1]
    search_output_dir = [main_dir + f"ChunkedSearch/Realization_{i}_{base_string}" for i in range(2, 7)][0:1]

    status_file_base = "status_file"
    # band_edges_path = population_directory + "band_edges.npy"

    directory_info = dict(
        base_string=base_string,
        population_directory=population_directory,
        main_dir=main_dir,
        population_subdir="ChunkedPopulations",
        search_subdir="ChunkedSearch",
        search_output_dir=search_output_dir,
        status_file_base=status_file_base,
        # band_edges_path=band_edges_path
    )

    verbose = True

    ntemps = 25

    search_settings = dict(
        nwalkers=80,
        ntemps=ntemps,
        ngroups_max = 500,
        nleaves=1,
        data_length=8192,
        # nsteps=1300,
        # burn=0,
        # thin_by=30,
        progress=True,
        # nsteps_per_checkpoint=100,   # stored samples between HDF5 writes
        nsteps_per_check=100,
        max_log_ll_cut = None,
        convergence_iter_count=20,
        max_steps_per_source=15000,
        max_miss_frac = 0.05,
    )

    sampler_settings = dict(
        search_settings=search_settings
    )

    snr_cut_info = dict(
        snr_min=5.0,
        snr_max=1e6,
    )

    return dict(
        real_map=realization_map,
        dir_info=directory_info, 
        waveform_kwargs=waveform_kwargs,
        verbose=verbose,
        sampler_settings=sampler_settings,
        snr_cut_info=snr_cut_info,
        )


def suggest_ntemps(snr, ndim):
    """The ntemps the old per-file heuristic would have picked for this SNR.

    d_d ~ snr**2, beta_knee = 2/d_d, then enough geometric rungs to walk from
    beta_knee up to 1. Use it to sanity-check NTEMPS against your loudest
    source; it is no longer called automatically.
    """
    d_d = float(snr) ** 2
    beta_knee = min(2.0 / d_d, 1.0)
    n = int(np.ceil(np.log(1.0 / beta_knee)
                    / np.log(1.0 + np.sqrt(2.0 / ndim)))) + 5
    return max(n, 6)


# def betas_for_d_d(d_d):
#     """Per-group ladder at the globally fixed ntemps (unchanged heuristic)."""
#     _, _, _, sampler_settings = get_settings()
#     ntemps = sampler_settings["ntemps"]
#     beta_knee = min(2.0 / d_d, 1.0)
#     n_dense = int(round(0.8 * ntemps))
#     n_sparse = ntemps - n_dense
#     betas_1 = np.logspace(np.log10(beta_knee), 0, n_dense)[::-1]
#     betas_2 = np.logspace(-10, np.log10(beta_knee), n_sparse - 1,
#                           endpoint=False)[::-1]
#     betas = np.concatenate([betas_1, betas_2, np.array([0.0])])
#     assert betas.shape[0] == ntemps
#     return betas




