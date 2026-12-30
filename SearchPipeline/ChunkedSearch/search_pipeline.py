import os
import re
import csv
import glob
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Union, List, Tuple

from abc import ABC

import h5py
import numpy as np
import pandas as pd

try:
    import cupy as cp
    from cupy.cuda.runtime import setDevice

    gpu_available = True
except ModuleNotFoundError:
    gpu_available = False

from eryn.paraensemble import ParaEnsembleSampler
from eryn.backends import HDFBackend
from eryn.state import ParaState, BranchSupplemental, State

from lisatools.sensitivity import get_sensitivity
from lisatools.utils.constants import YRSID_SI

from gbgpu.utils.utility import get_N

from possible_models import BaseTemplate, ThirdBodyTemplate, LogLikeFn, PriorTransformFn, fdot_limits

from search_settings import get_settings, suggest_ntemps


@dataclass
class Source:
    """One source, plus everywhere it came from and everything needed to resume it.

    Sources from many chunk files share one sampler now, so each one has to
    carry its own provenance (which output file it checkpoints to) and its own
    frequency band (which becomes its f0 prior).
    """
    params: np.ndarray          # physical-basis parameter vector
    orig_id: int
    realization: int
    chunk: int
    scenario: str
    out_fp: str                 # HDF5 this source checkpoints into
    band_lo: float              # Hz, this chunk's lower band edge
    band_hi: float              # Hz, upper edge
    # --- defaulted ---
    fdot_lo: float = 0.0 
    fdot_hi: float = 0.0
    N: int = 0              # chunk-level, from band_N()
    start_freq: int = 0     # chunk-level, bin index of the window's left edge
    d_d: float = 0.0      # source-level
    steps_done: int = 0
    coords: np.ndarray = None
    betas: np.ndarray = None


class SearchPipeline:
    def __init__(self, gpu, name, settings, scenario):
        self.name = name
        self.scenario = scenario
        self.gpu = gpu
        if gpu is not None:
            assert gpu_available
            self.use_gpu = True
            cp.cuda.runtime.setDevice(gpu)      # bare cp, not self.xp
        else:
            self.use_gpu = False

        self.settings = settings
        for key, val in self.settings.items():
            setattr(self, key, val)
        for key, val in self.sampler_settings.items():
            setattr(self, key, val)

        self.third_info = ThirdBodyTemplate(use_gpu=self.use_gpu)
        self.base_info = BaseTemplate(use_gpu=self.use_gpu)
        self.template_info = {"third": self.third_info, "base": self.base_info}

        self.ndim = self.template_info[self.name].ndim
        self.ndim_full = self.template_info[self.name].transform_fn["gb"].fill_dict["ndim_full"]

        self.df = 1 / self.waveform_kwargs["T"]

        self.AMP_PROBE = 1e-30
        self.N_CAP = 1024
        self.N_LADDER = ((1.0e-3, 256), (1.0e-2, 512), (3.0e-2, 2048))
        self._band_edges = {}

        self.LL_GOOD_LIM = -2.0

        self.build_sampler()
        self.run_mcmc()

    @property
    def xp(self):
        return cp if self.use_gpu else np

    @property
    def population_dir(self):
        return self.dir_info["population_directory"]

    @property
    def realization_number(self):
        return os.path.basename(self.population_dir.rstrip("/")).split("_")[-1]

    @property
    def band_edges_path(self):
        return self.population_dir + "band_edges.npy"

    # search quality report
    # ------------------------------------------------------------------
    def _to_cpu(self, arr):
        """cupy -> numpy, pass through numpy. Needed because np.where and
        python-level indexing on a cupy mask do the wrong thing silently."""
        return arr.get() if self.use_gpu else arr
    
    @property
    def ll_report_path(self) -> str:
        real_mapped = self.real_map[self.realization_number]
        d = os.path.join(self.dir_info["main_dir"], "Reports")
        os.makedirs(d, exist_ok=True)
        return os.path.join(
            d, f"ll_check_{self.scenario}_{real_mapped}_{self.name}"
               f"_{self.dir_info['base_string']}.csv"
        )

    def log_likelihood_checker(self, src, logl_max: float, steps: int = 0,
                               miss: float = np.nan, reason: str = "",
                               write: bool = True):
        # status is the RELATIVE criterion now. The absolute LL_GOOD_LIM is kept
        # only as a floor for faint sources, where miss is meaningless.
        good = miss < self.sampler_settings["max_miss_frac"]
        status = "good" if good else "bad"

        print(f"  LL CHECK  chunk {src.chunk:>5}  id {src.orig_id:>10}  "
              f"logl_max {logl_max:12.3f}  d_d {src.d_d:10.2f}  "
              f"miss {miss:8.4f}  steps {steps:>6}  {status.upper()} ({reason})")

        if not write:
            return good

        path = self.ll_report_path
        new_file = not os.path.exists(path)
        with open(path, "a") as fp:
            if new_file:
                fp.write("chunk,orig_id,f0,d_d,logl_max,miss,steps,reason,status\n")
            fp.write(f"{src.chunk},{src.orig_id},{src.params[1]:.12e},"
                     f"{src.d_d:.6e},{logl_max:.6e},{miss:.6e},"
                     f"{steps},{reason},{status}\n")
        return good
    
    def chunks_info(self):
        pairs = []
        for entry in os.listdir(self.population_dir):
            full = os.path.join(self.population_dir, entry)
            if os.path.isdir(full) and entry.startswith("Chunks_"):
                pairs.append((int(entry.split("_")[-1]), full))
        pairs.sort(key=lambda p: p[0])          # NUMERIC
        self.chunk_numbers = [p[0] for p in pairs]
        self.chunk_paths   = [p[1] for p in pairs]
        return self.chunk_numbers, self.chunk_paths

    def retrieve_input_file(self):
        """[(chunk, path), ...] still needing a run, numeric chunk order."""
        chunk_numbers, chunk_paths = self.chunks_info()
        real_mapped = self.real_map[self.realization_number]
        indicator = f"{self.scenario}_{real_mapped}"
        pop_file_str = f"SNR_RUN_pop_for_search_{indicator}.dat"
        out = []
        for chunk, cdir in zip(chunk_numbers, chunk_paths):
            p = os.path.join(cdir, pop_file_str)
            if not os.path.exists(p):
                continue
            if self.check_run_status(indicator, chunk):
                out.append((chunk, p))
            elif self.verbose:
                print(f"Not running {indicator} chunk {chunk}. Already done.")
        return out

    def cohorts(self):
        """[(N, [(chunk, path), ...]), ...] in increasing N.

        get_ll_special takes ONE scalar N per call. Every group resident in the
        sampler simultaneously must therefore share an N, and band_N is fixed per
        chunk -- so chunks are grouped by it and each group is drained before the
        next starts. Without this the kernel either raises ValueError (if a later
        slot wants a bigger N than slot 0) or silently calls N.fill(N[0]) and runs
        every group at the wrong width.
        """
        by_N = defaultdict(list)
        for chunk, path in self.retrieve_input_file():
            by_N[self.band_N(chunk)].append((chunk, path))
        return sorted(by_N.items())

    def check_run_status(self, indicator: str, chunk_num: int) -> bool:

        if not os.path.exists(self.status_file(chunk_num)):
            with open(self.status_file(chunk_num), "w") as fp:
                pass

        with open(self.status_file(chunk_num), "r") as fp:
            lines = fp.readlines()

        if f"{indicator}\n" in lines:
            # already run
            return False

        else:
            return True

    def add_to_status_file(self, indicator: str, chunk_num: int):

        if not os.path.exists(self.status_file(chunk_num)):
            with open(self.status_file(chunk_num), "w") as fp:
                pass

        with open(self.status_file(chunk_num), "a") as fp:
            fp.write(f"{indicator}\n")

        return

    def status_file(self, chunk_num) -> str:
        return self.dir_info["main_dir"] + "ChunkedSearch/Status_files/" + self.dir_info["status_file_base"] + f"_Chunk_{chunk_num}_" + self.dir_info["base_string"] + f"_{self.name}.txt"

    def build_sampler(self):
        self.ngroups = int(self.sampler_settings["ngroups_max"])
        self.tempering_kwargs = {"ntemps": self.ntemps, "Tmax": np.inf}

        self.f_min_arr = self.xp.zeros(self.ngroups, dtype=float)
        self.f_max_arr = self.xp.ones(self.ngroups, dtype=float)
        self.fdot_min_arr = self.xp.zeros(self.ngroups, dtype=float)
        self.fdot_max_arr = self.xp.ones(self.ngroups, dtype=float)
        self.prior_transform_fn = PriorTransformFn(
            self.f_min_arr, self.f_max_arr,
            self.fdot_min_arr, self.fdot_max_arr,
        )

        data_channels = [self.xp.zeros(self.data_length * self.ngroups, dtype=complex), self.xp.zeros(self.data_length * self.ngroups, dtype=complex)]
        psds = [self.xp.ones(self.data_length * self.ngroups, dtype=float), self.xp.ones(self.data_length * self.ngroups, dtype=float)]
        start_freq = self.xp.full(self.ngroups, int(1e-3 / self.df), dtype=np.int32)
        N_vals_in = self.xp.zeros(self.ngroups, dtype=int)
        d_d_all = self.xp.zeros(self.ngroups, dtype=float)

        self.log_like_fn = LogLikeFn(
            self.template_info[self.name].template_gen, data_channels, psds, start_freq,
            self.df, self.template_info[self.name].transform_fn, N_vals_in, self.data_length,
            d_d_all, **self.waveform_kwargs
        )
        self.N_max = int(self.data_length / 4)

        self.current_sources = [None] * self.ngroups
        self.steps_at_slot = np.zeros(self.ngroups, dtype=int)
        self.max_log_like = self.xp.full(self.ngroups, -np.inf)
        self.iters_at_max = self.xp.zeros(self.ngroups, dtype=int)

        self.sampler = ParaEnsembleSampler(
            self.ndim,
            self.nwalkers,
            self.ngroups,
            self.log_like_fn,
            self.template_info[self.name].priors,
            tempering_kwargs=self.tempering_kwargs,
            args=[],
            kwargs={},
            gpu=self.gpu,
            periodic=self.template_info[self.name].periodic,
            backend=None,
            update_fn=None,
            update_iterations=-1,
            stopping_fn=None,  # To add in future
            stopping_iterations=-1,
            name="gb",
            prior_transform_fn=self.prior_transform_fn,
            provide_supplemental=True,
        )

        coords = self.xp.zeros((self.ngroups, self.ntemps, self.nwalkers, self.ndim))

        branch_supp_base_shape = (self.ngroups, self.ntemps, self.nwalkers)

        data_inds = self.xp.repeat(self.xp.arange(self.ngroups, dtype=np.int32)[:, None], self.ntemps * self.nwalkers, axis=-1).reshape(self.ngroups, self.ntemps, self.nwalkers)
        branch_supps = {"gb": BranchSupplemental(
            {"data_inds": data_inds}, base_shape=branch_supp_base_shape, copy=True
        )}

        groups_running = self.xp.zeros(self.ngroups, dtype=bool)
        self.start_state = ParaState({"gb": coords}, groups_running=groups_running, branch_supplemental=branch_supps)
        self.start_state.log_prior = self.xp.zeros((self.ngroups, self.ntemps, self.nwalkers))
        self.start_state.log_like = self.xp.zeros((self.ngroups, self.ntemps, self.nwalkers))
        self.start_state.betas = self.xp.ones((self.ngroups, self.ntemps))

    # load one source in one group slot.
    def initial_coords(self, src):
        """Fresh draw for one source, in the PHYSICAL basis.

        With per-group priors on, priors["gb"].rvs() returns f0 and fdot on the
        unit cube (that is the basis the shared prior is defined in), so those
        two columns are mapped back to physical here. The sampler state always
        holds physical coordinates; only the copy handed to logpdf is
        transformed, inside compute_log_prior.

        Done explicitly rather than via PriorTransformFn.transform_from_prior_basis
        because that method expects a full (ngroups, ntemps, nwalkers, ndim) array.
        """

        p0 = self.template_info[self.name].priors["gb"].rvs(size=(self.ntemps, self.nwalkers))
        i_f0, i_fdot = PriorTransformFn.I_F0, PriorTransformFn.I_FDOT
        p0[:, :, i_f0] = src.band_lo + p0[:, :, i_f0] * (src.band_hi - src.band_lo)
        p0[:, :, i_fdot] = src.fdot_lo + p0[:, :, i_fdot] * (src.fdot_hi - src.fdot_lo)
        return p0

    def band_N(self, chunk: int) -> int:
        """N for every source in this chunk: get_N at the band's TOP edge.

        Must be byte-identical to population_chunker.n_at() or the waveform is
        wider than the band it was assigned to and the data window truncates it.
        """

        edges = self.band_edges()
        return min(
            int(get_N(self.AMP_PROBE, float(edges[chunk + 1]),
                      self.waveform_kwargs["T"],
                      oversample=self.waveform_kwargs["oversample"]).item()),
            self.N_CAP,
        )

    def band_edges(self):
        """The frequency grid this realization's files were chunked on (Hz)."""
        realization = self.realization_number
        if realization not in self._band_edges:
            path = self.band_edges_path
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"{path} not found. population_chunker.py writes it "
                    "alongside the Chunks_* directories; the f0 priors are "
                    "derived from it."
                )
            self._band_edges[realization] = np.load(path)
        return self._band_edges[realization]

    def band_limits(self, realization, chunk):
        edges = self.band_edges()

        if not 0 <= chunk < len(edges) - 1:
            raise IndexError(
                f"chunk {chunk} outside the grid of {len(edges) - 1} bands "
                f"for realization {realization}"
            )

        f_lo = float(edges[chunk])
        f_hi = float(edges[chunk + 1])
        
        N = self.band_N(chunk)
        if chunk < len(edges) - 2:          # last band is clamped to GRID_F_HI
            expected = 2.0 * N * self.df
            assert abs((f_hi - f_lo) - expected) < 0.5 * self.df, (
                f"chunk {chunk}: band is {f_hi - f_lo:.6e} Hz but get_N says "
                f"{N} -> {expected:.6e} Hz. The chunks were built with a "
                f"different Tobs or oversample than this run "
                f"(df={self.df:.6e}, T={self.waveform_kwargs['T']:.8e})."
            )

        fd_lo, fd_hi = fdot_limits(f_lo, f_hi)
        return f_lo, f_hi, fd_lo, fd_hi

    def information_generator(self, chunk_list=None):
        for chunk, filepath in (chunk_list if chunk_list is not None
                                else self.retrieve_input_file()):
            f_lo, f_hi, fd_lo, fd_hi = self.band_limits(self.realization_number, chunk)
            N = self.band_N(chunk)

            # window must hold the band (2N bins) plus half a footprint of
            # straddle on each side (N bins total). 3N <= data_length.
            assert 3 * N <= self.data_length, (
                f"chunk {chunk}: N={N} needs >= {3 * N} bins, "
                f"data_length={self.data_length}"
            )

            f_mid = 0.5 * (f_lo + f_hi)
            i0 = int(f_mid / self.df) - self.data_length // 2
            i0 = max(i0, 0)
            sl = slice(i0, i0 + self.data_length)

            fd_grid = (np.arange(i0, i0 + self.data_length)) * self.df
            psd_arr = get_sensitivity(
                fd_grid, sens_fn="noisepsd_AE", model="SciRDv1",
                includewd=self.waveform_kwargs["T"] / YRSID_SI,
            )
            # fd_grid[0] == 0 only when i0 == 0; get_sensitivity returns nan there
            psd_arr[~np.isfinite(psd_arr)] = psd_arr[np.isfinite(psd_arr)][0]
            assert np.isfinite(psd_arr).all()
            psd = [self.xp.asarray(psd_arr), self.xp.asarray(psd_arr)]

            wk = {k: v for k, v in self.waveform_kwargs.items()
                  if k not in ("oversample", "N", "Nobs")}
            wk["N"] = N

            out_fp = self.get_out_fp(chunk)

            # ---- per-SOURCE ---------------------------------------------------
            frame = pd.read_csv(filepath, delimiter=",").rename(columns={"# Amp": "Amp"})
            # ALWAYS 14 columns: the data is the third-body signal regardless of
            # which template is searching it. self.name picks the template, not
            # the injection.
            params = frame.iloc[:, :14].to_numpy()
            orig_ids = frame["orig_id"].to_numpy().astype(int)
            snrs = frame["snr"].to_numpy()
            for row, oid, snr in zip(params, orig_ids, snrs):

                if self.check_if_source_has_been_run(out_fp, str(int(oid))):
                    if self.verbose:
                        print(f"{int(oid)} already in {out_fp}, skipping.")
                    continue

                if not (self.snr_cut_info["snr_min"] <= snr <= self.snr_cut_info["snr_max"]):
                    continue

                row = row.copy()
                row[7] %= 2 * np.pi                      # lam into [0, 2pi)
                
                A_inj, E_inj = self.third_info.template_gen.inject_signal(
                    *row[:, None], **wk
                )
                data = [self.xp.asarray(A_inj[sl].copy()),
                        self.xp.asarray(E_inj[sl].copy())]
                del A_inj, E_inj                          # ~400 MB back, every source

                d_d = (4.0 * self.df * self.xp.sum(
                    (data[0].conj() * data[0] + data[1].conj() * data[1]) / psd[0]
                )).real.item()

                src = Source(
                    params=row,
                    orig_id=int(oid),
                    realization=self.realization_number,
                    chunk=chunk,
                    scenario=self.scenario,
                    out_fp=out_fp,
                    band_lo=f_lo,
                    band_hi=f_hi,
                    fdot_lo=fd_lo,
                    fdot_hi=fd_hi,
                    N=N,
                    start_freq=i0,
                    d_d=d_d,
                )
                yield src, data, psd

    def setup_next_source(self, info_iterator) -> bool:
        """Pull one source and install it in the first free group slot.

        Returns True when the generator is exhausted (nothing installed),
        False when a source was installed. Everything this writes is indexed
        by the slot g; nothing else in the sampler knows about sources.
        """
        try:
            src, data, psd = next(info_iterator)
        except StopIteration:
            return None

        # first free slot. argmin on a bool array = first False.
        g = int(self.start_state.groups_running.argmin().item())
        assert not bool(self.start_state.groups_running[g]), "no free group slot"

        # ---- data + psd into the flattened (ngroups * data_length) arrays ----
        sl = slice(g * self.data_length, (g + 1) * self.data_length, 1)
        llf = self.sampler.log_like_fn
        llf.data[0][sl] = data[0]
        llf.data[1][sl] = data[1]
        llf.psd[0][sl] = psd[0]
        llf.psd[1][sl] = psd[1]

        # ---- per-group scalars ----------------------------------------------
        llf.start_freq[g] = src.start_freq
        assert src.N == int(llf.N_vals[g]), (
            f"slot {g}: source N={src.N}, cohort N={int(llf.N_vals[g])}"
            ) # per-group N not allowed in get_ll_special
        llf.d_d_all[g] = src.d_d

        # # some gbgpu code paths read template_gen.d_d directly rather than
        # # d_d_all; harmless to set, but it is a SINGLE scalar shared by every
        # # group, so never rely on it being correct for group g once another
        # # group is installed.
        # self.template_info[self.name].template_gen.d_d = src.d_d

        # ---- the f0/fdot prior for this group IS this chunk's band ----------
        ptf = self.sampler.prior_transform_fn
        ptf.f_min[g] = src.band_lo
        ptf.f_max[g] = src.band_hi
        ptf.fdot_min[g] = src.fdot_lo
        ptf.fdot_max[g] = src.fdot_hi

        # ---- coords + betas: fresh draw, or resume -------------------------
        if src.coords is None:
            coords = self.initial_coords(src)
            betas = self.beta_ladder(src.d_d)
        else:
            coords = src.coords
            betas = src.betas
        self.start_state.branches["gb"].coords[g] = self.xp.asarray(coords)
        self.start_state.betas[g] = self.xp.asarray(betas)

        # Null the WHOLE arrays rather than zeroing slot g. Whatever was in this
        # slot belongs to the source that previously held it, and any non-None
        # value is taken by eryn as already computed -- which is exactly how one
        # source silently inherits another's likelihood (and its convergence).
        # None forces a full recompute on the next run_mcmc: one extra likelihood
        # evaluation per installed source, nothing next to a step block.
        self.start_state.log_like = None
        self.start_state.log_prior = None

        self.start_state.groups_running[g] = True

        # ---- registry -------------------------------------------------------
        self.current_sources[g] = src
        self.steps_at_slot[g] = src.steps_done
        self.max_log_like[g] = -np.inf
        self.iters_at_max[g] = 0

        if self.verbose:
            print(f"slot {g} <- id {src.orig_id} (chunk {src.chunk}, "
                  f"N={src.N}, d_d={src.d_d:.1f}, "
                  f"band [{src.band_lo:.6e}, {src.band_hi:.6e}] Hz)")

        # The generator's arrays are now copied into the sampler's, so drop our
        # references. No free_all_blocks() here: these are ~4 MB and installing
        # a source happens every time a slot frees. Returning memory to CUDA on
        # every install just buys a cudaMalloc on the next allocation. The pool
        # flush belongs in readout, where a converged group's full state dies.
        del data, psd

        return g

    # output bookkeeping (called by information_generator)
    def get_out_fp(self, chunk: int) -> str:
        """HDF5 every source in this chunk checkpoints into."""
        d = os.path.join(self.dir_info["search_output_dir"], f"Chunk_{chunk}")
        os.makedirs(d, exist_ok=True)
        real_mapped = self.real_map[self.realization_number]
        return os.path.join(
            d,
            f"{self.dir_info['base_string']}_search_{self.scenario}_"
            f"{real_mapped}_c{chunk}_{self.name}.h5",
        )

    def check_if_source_has_been_run(self, out_fp: str, group_name: str) -> bool:
        if not os.path.exists(out_fp):
            return False
        with h5py.File(out_fp, "r") as fp:
            return group_name in fp

    # per-group temperature ladder
    def beta_ladder(self, d_d: float) -> np.ndarray:
        beta_knee = 2.0 / d_d
        if beta_knee >= 1.0:
            return np.concatenate([np.logspace(-10.0, 0.0, self.ntemps - 1)[::-1],
                                np.array([0.0])])
        betas = np.logspace(np.log10(beta_knee), 0.0, self.ntemps - 1)[::-1]
        # print("betas", np.concatenate([betas, np.array([0.0])]))
        return np.concatenate([betas, np.array([0.0])])
        

    def run_mcmc(self):
        nsteps_per_check = self.sampler_settings["nsteps_per_check"]
        progress = self.sampler_settings["progress"]

        for N_val, chunk_list in self.cohorts():
            chunks_seen = set()                 
            if self.verbose:
                print(f"\n=== N={N_val}: {len(chunk_list)} chunk(s), "
                      f"{chunk_list[0][0]}..{chunk_list[-1][0]} ===")

            self.sampler.log_like_fn.N_vals[:] = N_val

            info_iterator = self.information_generator(chunk_list)
            exhausted = False

            while True:
                while not exhausted and not bool(self.xp.all(self.start_state.groups_running)):
                    g = self.setup_next_source(info_iterator)
                    if g is None:
                        exhausted = True
                    else:
                        chunks_seen.add(self.current_sources[g].chunk)

                if not bool(self.xp.any(self.start_state.groups_running)):
                    break          # cohort drained

                self.start_state = self.sampler.run_mcmc(
                    self.start_state, nsteps_per_check, progress=progress, store=False,
                )
                end, now_max, miss, reasons = self.convergence_checker(nsteps_per_check)
                for g in np.where(end)[0]:
                    self.readout(int(g), now_max[g], miss[g], reasons[g])
                if end.any() and self.use_gpu:
                    self.xp.get_default_memory_pool().free_all_blocks()

            real_mapped = self.real_map[self.realization_number]
            indicator = f"{self.scenario}_{real_mapped}"
            for chunk in sorted(chunks_seen):
                self.add_to_status_file(indicator, chunk)

            if self.verbose:
                print(f"{self.name} complete: {len(chunks_seen)} chunk(s).")
                if os.path.exists(self.ll_report_path):
                    with open(self.ll_report_path) as fp:
                        rows = list(csv.DictReader(fp))
                    n_good = sum(r["status"] == "good" for r in rows)
                    print(f"LL report: {n_good}/{len(rows)} good "
                        f"({100 * n_good / max(len(rows), 1):.1f}%) "
                        f"-> {self.ll_report_path}")
            
            
    def convergence_checker(self, nsteps_this_block: int):
        cut = self.sampler_settings.get("max_log_ll_cut", None)
        conv_count = self.sampler_settings["convergence_iter_count"]
        max_steps = self.sampler_settings["max_steps_per_source"]

        running = self.start_state.groups_running
        now_max = self.start_state.log_like.max(axis=(1, 2))

        # improvement bookkeeping, on whatever device the state lives on
        improved = now_max > self.max_log_like
        self.iters_at_max[improved & running] = 0
        self.iters_at_max[(~improved) & running] += 1
        self.max_log_like[improved & running] = now_max[improved & running]

        running_cpu = self._to_cpu(running)
        self.steps_at_slot[running_cpu] += nsteps_this_block

        now_max_cpu = self._to_cpu(now_max)

        # miss = fraction of signal power NOT recovered. 0 = perfect template,
        # 1 = found nothing. This is the criterion that works across a catalogue
        # spanning d_d from 1e-3 to 1e5: an absolute nat cut flags a d_d=12836
        # source that recovered 99.95% of its power as a failure.
        d_d = self._to_cpu(self.sampler.log_like_fn.d_d_all)
        miss = np.where(d_d > 0, (-2.0 * now_max_cpu) / np.maximum(d_d, 1e-30), np.inf)

        converged = running_cpu & (miss < self.sampler_settings["max_miss_frac"])
        if cut is not None:                       # absolute floor, for faint sources
            converged |= running_cpu & (now_max_cpu > cut)

        stalled = (self._to_cpu(self.iters_at_max) > conv_count) & running_cpu
        timed_out = (self.steps_at_slot > max_steps) & running_cpu

        end = converged | stalled | timed_out
        reasons = np.where(converged, "converged",
                  np.where(stalled, "stalled", "timed_out"))
        return end, now_max_cpu, miss, reasons
    
    def readout(self, g: int, logl_max: float, miss: float, reason: str):
        src = self.current_sources[g]
        if src is None:
            return

        output_state = State(
            {"gb": self._to_cpu(self.start_state.branches["gb"].coords[g])},
            log_like=self._to_cpu(self.start_state.log_like[g]),
            log_prior=self._to_cpu(self.start_state.log_prior[g]),
            betas=self._to_cpu(self.start_state.betas[g]),
            random_state=np.random.get_state(),
        )

        group_name = str(int(src.orig_id))
        backend_tmp = HDFBackend(src.out_fp, name=group_name)
        backend_tmp.reset(self.nwalkers, self.ndim,
                          ntemps=self.ntemps, branch_names=["gb"])
        backend_tmp.grow(1, None)
        accepted = np.zeros((self.ntemps, self.nwalkers), dtype=bool)  # unused, required
        backend_tmp.save_step(output_state, accepted)

        with h5py.File(backend_tmp.filename, "a") as fp:
            keep = fp[group_name].create_group("keep_info")
            for i, key in enumerate([
                "Amp", "f0", "fdot", "fddot", "phi0", "iota", "psi",
                "lam", "beta", "A2", "omegabar", "e2", "P2", "T2",
            ]):
                keep.attrs[key] = float(src.params[i])
            keep.attrs["orig_id"] = int(src.orig_id)
            keep.attrs["chunk"] = int(src.chunk)
            keep.attrs["scenario"] = src.scenario
            keep.attrs["realization"] = str(src.realization)
            keep.attrs["band_lo"] = src.band_lo
            keep.attrs["band_hi"] = src.band_hi
            keep.attrs["N"] = int(src.N)
            keep.attrs["start_freq"] = int(src.start_freq)
            keep.attrs["d_d"] = src.d_d
            keep.attrs["snr"] = float(np.sqrt(src.d_d))
            keep.attrs["beta_knee"] = 2.0 / src.d_d
            keep.attrs["tempered"] = bool(src.d_d > 2.0)
            keep.attrs["logl_max"] = float(logl_max)
            keep.attrs["steps_used"] = int(self.steps_at_slot[g])
            keep.attrs["end_reason"] = str(reason)
            keep.attrs["miss"] = float(miss)
            try:
                prop = self._to_cpu(self.sampler.swaps_proposed)
                acc = self._to_cpu(self.sampler.swaps_accepted)
                keep.attrs["swap_accept_cold"] = (
                    float(acc[g, 0] / prop[g, 0]) if prop[g, 0] > 0 else np.nan)
            except AttributeError:
                pass

        self.log_likelihood_checker(
            src, float(logl_max),
            steps=int(self.steps_at_slot[g]),
            miss=float(miss),
            reason=str(reason),
        )

        # hand the slot back, wiped
        self.current_sources[g] = None
        self.start_state.groups_running[g] = False
        self.max_log_like[g] = -np.inf
        self.iters_at_max[g] = 0
        self.steps_at_slot[g] = 0
