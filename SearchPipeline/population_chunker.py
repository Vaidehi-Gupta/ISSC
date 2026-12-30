#!/usr/bin/env python3
"""Split pop_for_search populations into frequency chunks (erebor get_n rule).

WHAT THIS DOES
--------------
1. Builds ONE global frequency band grid from the erebor ``get_n`` width rule:
   each band is ``2 * get_N(f_top) / Tobs`` Hz wide, packed left to right.
2. Reads every ``pop_for_search`` .dat for a realization (8 scenarios).
3. Assigns each source to the band containing its f0.
4. Writes one .dat per (chunk, scenario), preserving the original header and
   the original text of every row byte for byte.

OUTPUT LAYOUT
-------------
    {output_dir}/Realization_{N}/
        band_edges.npy              <- the grid, shared by all scenarios
        band_manifest.csv           <- per-band bounds, N, padding, occupancy
        Chunks_0/
            FINAL_RUN_2_pop_for_search_{scen}_{real}.dat   (x8)
        Chunks_1/
            ...

THE GRID IS DATA-INDEPENDENT. It depends only on (GRID_F_LO, GRID_F_HI, TOBS,
OVERSAMPLE), so band 437 is the same frequency interval in every scenario and
every realization. Do not derive the bounds from the data or that breaks.

TOBS AND DF MUST MATCH THE SEARCH. The band edges are frequencies, but the
search turns them into bin indices with its own ``df = 1/T``. If this file and
search_settings.py disagree about Tobs by even one time step, every band lands
on a different bin and the data window no longer sits on the band it claims to.
Both use ``YEAR`` from gbgpu.utils.constants -- the same constant get_N itself
is built against -- so keep it that way on both sides.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# gbgpu supplies the production get_N. Never reimplement it -- the band grid
# and the waveform generator must agree or sources fall outside their chunk.
#
# YEAR is imported explicitly rather than by wildcard: a wildcard here runs
# AFTER get_N is bound and would silently shadow it (or np) if gbgpu's
# constants module ever exported a name that collides.
from gbgpu.utils.utility import get_N
from gbgpu.utils.constants import YEAR

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

DT = 15.0
TOBS = int(4.0 * YEAR / DT) * DT   # truncated to a whole number of samples
DF = 1.0 / TOBS                    # the bin width the search must also use

# Grid bounds. Fixed constants ON PURPOSE -- padded outside the data range
# (9e-5 .. 0.02359 Hz) so every source lands strictly inside a band. Changing
# these renumbers every chunk, so change them once or never.
GRID_F_LO = 8.0e-5
GRID_F_HI = 2.40e-2

# oversample=2 doubles get_N across the whole grid: 256 / 512 / 2048 bins in
# the three table regimes. Chosen for waveform accuracy -- oversample=1 gave
# N=128 below 1 mHz, which is a coarse representation of the slow part.
#
# Above 10 mHz raw get_N reaches 2048 and N_CAP cuts it back to 1024, so the
# ladder is 256 / 512 / 1024. That clamp is intentional (see N_CAP), and both
# the grid and the search apply it, so they stay consistent.
#
# This value MUST equal search_settings.py's waveform_kwargs["oversample"]:
# SearchPipeline.band_N() recomputes N with that setting, and these band
# widths were built with this one.
OVERSAMPLE = 2

# Hard ceiling on N from gbgpu.thirdbody's GPU memory budget. n_at() clamps to
# this so the bands can never be narrower than the waveform the search will
# actually generate. If it starts clamping, your grid and your waveforms have
# drifted apart -- describe_grid() says so loudly.
N_CAP = 1024

# get_N's SNR branch is keyed on amplitude; erebor calls it with a negligible
# amp so only the frequency lookup table is in play. Match that exactly.
AMP_PROBE = 1e-30

# Directory / file naming.
CHUNK_DIR_FMT = "Chunks_{:d}"        # zero-pad with "Chunks_{:04d}" if you
                                     # want `ls` to sort correctly
REALIZATION_DIR_FMT = "Realization_{}"

F0_COLUMN = "f0"
DELIMITER = ","


# ---------------------------------------------------------------------------
# 1. THE BAND GRID
# ---------------------------------------------------------------------------

def n_at(f: float, Tobs: float = TOBS, oversample: int = OVERSAMPLE) -> int:
    """Waveform footprint at frequency ``f``, in frequency bins, clamped to N_CAP.

    A source occupies N bins centred on its f0, where N is the number of
    samples the FastGB 'slow part' (Doppler wobble, antenna modulation, chirp)
    needs across Tobs. N samples in -> N bins out.

    The clamp mirrors what gbgpu.thirdbody will do at search time. Binning and
    waveform generation have to agree on N or the chunks stop matching the
    signals in them -- so whatever N the search is forced to use, the grid uses
    the same one. At OVERSAMPLE=2 the raw get_N reaches 2048 at the top of the
    grid and this clamp cuts it to 1024, which is deliberate: 2048 is above
    what the shared-memory likelihood can run on a V100.
    """
    return min(int(get_N(AMP_PROBE, f, Tobs, oversample=oversample).item()),
               N_CAP)


def n_uncapped(f: float, Tobs: float = TOBS,
               oversample: int = OVERSAMPLE) -> int:
    """Raw get_N, no clamp -- used only to report whether N_CAP is biting."""
    return int(get_N(AMP_PROBE, f, Tobs, oversample=oversample).item())


def band_width(f_lo: float, Tobs: float = TOBS, oversample: int = OVERSAMPLE) -> float:
    """Width of the band starting at ``f_lo``, in Hz.

    The rule is ``w = 2 * get_N(f_lo + w) / Tobs`` -- sized at the band's TOP
    edge, because the footprint grows with frequency and the widest source in
    a band is the highest-frequency one. That is circular (the top edge is
    f_lo + w, and w is the unknown), so it is solved by iterating from below.

    get_N is a monotone step function, so the sequence is non-decreasing over
    a finite value set and lands on the least fixed point EXACTLY -- one pass
    for bands inside a table regime, two for bands straddling a step
    (1 mHz, 10 mHz, 30 mHz).
    """
    w = 2.0 * n_at(f_lo, Tobs, oversample) * (1.0 / Tobs)
    for _ in range(32):
        w_next = 2.0 * n_at(f_lo + w, Tobs, oversample) * (1.0 / Tobs)
        if w_next == w:
            return w
        if w_next < w:
            # get_N must never decrease with f; if it does, the iteration
            # oscillates instead of converging. Fail loudly.
            raise RuntimeError(
                f"get_N is not monotone at f={f_lo:.6e} Hz "
                f"(w {w:.6e} -> {w_next:.6e}). Cannot size bands."
            )
        w = w_next
    raise RuntimeError(f"band width did not converge at f={f_lo:.6e} Hz")


def build_band_edges(
    f_lo: float = GRID_F_LO,
    f_hi: float = GRID_F_HI,
    Tobs: float = TOBS,
    oversample: int = OVERSAMPLE,
) -> np.ndarray:
    """Ascending band edges (Hz). ``len(edges) - 1`` bands, no gaps, no overlap.

    Packing is left to right from f_lo, every band at its own minimum width.
    That maximises the band count -- the finest chunking the width rule allows.
    """
    if f_hi <= f_lo:
        raise ValueError(f"empty grid range [{f_lo:.4e}, {f_hi:.4e}]")

    edges = [float(f_lo)]
    f = float(f_lo)
    while f < f_hi:
        f = min(f + band_width(f, Tobs, oversample), f_hi)
        edges.append(f)

    # The final band is clamped to f_hi and absorbs the remainder. If that
    # leftover is narrower than the TOP band's own floor it would be an
    # undersized sliver that cannot hold a source, so merge it backwards.
    floor_top = 2.0 * n_at(f_hi, Tobs, oversample) * (1.0 / Tobs)
    if len(edges) >= 3 and edges[-1] - edges[-2] < floor_top:
        del edges[-2]

    out = np.asarray(edges, dtype=float)
    assert np.all(np.diff(out) > 0), "band edges must be strictly ascending"
    return out


def band_padding(edges: np.ndarray, Tobs: float = TOBS,
                 oversample: int = OVERSAMPLE) -> np.ndarray:
    """Half-footprint at each edge: ``N * df / 2`` Hz.

    A source sitting exactly on an edge has half its N bins on each side, so
    it spills this far into the neighbouring band. Sources are ASSIGNED by f0
    (unambiguous), but when you later cut the DATA for a chunk you should
    widen the window by this much on each side or you will truncate the
    straddlers. Roughly half of all sources straddle -- that is structural,
    not a tuning failure.
    """
    return np.array([n_at(float(f), Tobs, oversample) * (1.0 / Tobs) / 2.0
                     for f in edges])


def infer_mult(Tobs: float = TOBS, oversample: int = OVERSAMPLE) -> int:
    """Recover the Tobs multiplier get_N is actually applying at this Tobs.

    Below 1 mHz the frequency table returns 32, so
    ``get_N(f<1mHz) == 32 * mult * oversample``. Inverting that reports the
    bracket get_N landed in, measured rather than assumed.

    Worth printing every run. The mult ladder steps at whole-year boundaries
    of Tobs/YEAR, and TOBS here sits exactly on the 4-year boundary (truncated
    to a whole number of samples, so a hair below it). A change to DT or to
    the 4.0 multiplier can tip it across, and crossing one boundary DOUBLES
    every band width without raising anything.
    """
    return int(round(n_at(5e-4, Tobs, oversample) / (32 * oversample)))


def expected_mult(Tobs: float = TOBS, year: float = YEAR) -> int:
    """The mult implied by a <=1 / <=2 / <=4 / else-8 year ladder.

    This is THIS FILE'S model of the ladder, not get_N's. We now share get_N's
    own YEAR constant, so the year value is no longer a source of disagreement
    -- but the thresholds below are still a guess at gbgpu's internals. If this
    disagrees with infer_mult(), trust infer_mult(): it measured, this one
    assumed. The disagreement is informational, not an error.
    """
    r = Tobs / year
    return 1 if r <= 1.0 else 2 if r <= 2.0 else 4 if r <= 4.0 else 8


def find_mult_boundary(Tobs: float = TOBS, oversample: int = OVERSAMPLE
                       ) -> float | None:
    """Largest Tobs strictly BELOW the current one that sits in a lower mult
    bracket, found by bisection. ``None`` if already in the lowest bracket.

    get_N's internal bracket thresholds are not exposed, so rather than guess
    them, probe the function itself: bisect on Tobs until the measured mult
    flips. The answer tells you how much margin you have -- how far Tobs would
    have to shrink before every band width halves. If that margin is a few
    seconds, your grid is sitting on a cliff edge.
    """
    m0 = infer_mult(Tobs, oversample)
    lo = 1.0e6
    if infer_mult(lo, oversample) >= m0:
        return None                      # already in the lowest bracket
    hi = float(Tobs)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if infer_mult(mid, oversample) < m0:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-9:
            break
    return lo


def describe_grid(edges: np.ndarray, Tobs: float = TOBS,
                  oversample: int = OVERSAMPLE) -> str:
    """Human-readable grid summary, the get_N ladder, and a mult sanity check.

    READ THE LADDER before trusting a run. It shows (a) which mult bracket
    get_N actually landed in and (b) where its N cap bites. Both silently
    change every band width, and neither raises an error on its own.
    """
    w = np.diff(edges)
    m_actual = infer_mult(Tobs, oversample)
    m_assumed = expected_mult(Tobs, YEAR)

    lines = [
        f"Tobs        = {Tobs:.8e} s  ({Tobs / YEAR:.9f} yr, YEAR={YEAR:.6f} s)",
        f"df = 1/Tobs = {1.0 / Tobs:.6e} Hz   <- search_settings.py must match",
        f"oversample  = {oversample}",
        f"grid        = [{edges[0]:.6e}, {edges[-1]:.6e}] Hz",
        f"bands       = {len(edges) - 1}",
        f"width       = min {w.min():.4e} / med {np.median(w):.4e} "
        f"/ max {w.max():.4e} Hz",
        f"get_N mult  = {m_actual}  (this file's ladder model says {m_assumed})",
    ]

    if m_actual != m_assumed:
        # Informational only. m_actual is measured from get_N and is the one
        # the bands were built with; m_assumed comes from the threshold guess
        # in expected_mult(). A mismatch just means gbgpu's internal bracket
        # boundaries differ from that guess -- the grid is still self-consistent.
        lines.append(
            "  (note: measured mult differs from this file's assumed ladder. "
            "The bands used the MEASURED value, so the grid is consistent; "
            "expected_mult()'s thresholds are the thing that is approximate.)"
        )

    boundary = find_mult_boundary(Tobs, oversample)
    if boundary is not None:
        lines.append(
            f"  mult drops below {m_actual} at Tobs < {boundary:.6e} s "
            f"(margin {Tobs - boundary:.3e} s). Crossing it halves every band."
        )

    probes = (1e-4, 5e-4, 2e-3, 8e-3, 1.2e-2, 2.0e-2, 2.359e-2)
    raw_max = max(n_uncapped(f, Tobs, oversample) for f in probes)
    lines += ["", f"N cap       = {N_CAP} (gbgpu.thirdbody GPU budget)"]
    if raw_max > N_CAP:
        lines += [
            "",
            f"  N_CAP is clamping: raw get_N reaches {raw_max}, capped to {N_CAP}.",
            "  This is EXPECTED at OVERSAMPLE=2 -- the shared-memory likelihood",
            f"  cannot run above N={N_CAP} on a V100. Bands are sized at the clamp",
            f"  and search_pipeline.N_CAP must be {N_CAP} to match.",
        ]
    else:
        lines.append(
            f"  raw get_N peaks at {raw_max} -- under the cap, no clamping. "
            "Grid and waveform N agree."
        )

    lines += ["", "get_N ladder:"]
    for f in probes:
        N = n_at(f, Tobs, oversample)
        raw = n_uncapped(f, Tobs, oversample)
        tag = f"  (clamped from {raw})" if raw > N else ""
        lines.append(
            f"   f0 = {f * 1e3:8.3f} mHz   N = {N:6d}   "
            f"band = 2N/Tobs = {2 * N / Tobs:.4e} Hz{tag}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. READING THE POPULATION FILES
# ---------------------------------------------------------------------------

def read_population(path: Path) -> tuple[str, list[str], np.ndarray]:
    """Return ``(header_line, data_lines, f0_array)``.

    Deliberately NOT np.genfromtxt + np.savetxt. Round-tripping through numpy
    reformats every float (17-digit repr, possible precision drift) and can
    reorder or rename columns via dtype inference. Keeping the raw text means
    a chunk file is a byte-exact subset of its parent, and the only thing this
    code parses is the single f0 column it actually needs.
    """
    with open(path, "r") as fh:
        header_line = fh.readline().rstrip("\n")
        data_lines = [ln.rstrip("\n") for ln in fh if ln.strip()]

    cols = [c.strip() for c in header_line.split(DELIMITER)]
    if F0_COLUMN not in cols:
        raise ValueError(
            f"{path.name}: no '{F0_COLUMN}' column. Header: {cols}"
        )
    i_f0 = cols.index(F0_COLUMN)

    f0 = np.empty(len(data_lines), dtype=float)
    for i, ln in enumerate(data_lines):
        try:
            f0[i] = float(ln.split(DELIMITER)[i_f0])
        except (ValueError, IndexError) as exc:
            raise ValueError(
                f"{path.name} line {i + 2}: cannot parse f0 -- {exc}"
            ) from exc

    return header_line, data_lines, f0


def find_population_files(f0_dir: Path, real_name: str,
                          pattern: str = "SNR_RUN_pop_for_search_*_{real}.dat"
                          ) -> list[Path]:
    """All scenario files for one realization, sorted by name."""
    files = sorted(f0_dir.glob(pattern.format(real=real_name)))
    if not files:
        raise FileNotFoundError(
            f"no files matching {pattern.format(real=real_name)!r} in {f0_dir}"
        )
    return files


# ---------------------------------------------------------------------------
# 3. ASSIGNMENT
# ---------------------------------------------------------------------------

def assign_bands(f0: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Band index per source. Raises if any source is outside the grid.

    ``side="right"`` means a source sitting exactly on an edge belongs to the
    band ABOVE it, so bands are half-open [lo, hi) and no source is counted
    twice. Out-of-range is an error, not a silent -1: a source you cannot
    place is a grid-bounds bug you want to hear about now.
    """
    f0 = np.asarray(f0, dtype=float)
    outside = (f0 < edges[0]) | (f0 >= edges[-1])
    if outside.any():
        bad = f0[outside]
        raise ValueError(
            f"{outside.sum()} source(s) outside the grid "
            f"[{edges[0]:.6e}, {edges[-1]:.6e}] Hz: "
            f"min {bad.min():.6e}, max {bad.max():.6e}. "
            "Widen GRID_F_LO / GRID_F_HI (and renumber every chunk)."
        )
    return np.searchsorted(edges, f0, side="right") - 1


# ---------------------------------------------------------------------------
# 4. WRITING THE CHUNKS
# ---------------------------------------------------------------------------

def write_chunks(
    sources: dict[str, tuple[str, list[str], np.ndarray]],
    edges: np.ndarray,
    out_root: Path,
    *,
    write_empty_scenarios: bool = True,
    create_empty_chunks: bool = False,
    dry_run: bool = False,
) -> np.ndarray:
    """Write one .dat per (chunk, scenario). Returns per-band occupancy.

    Args:
        sources: ``{filename: (header, data_lines, band_index_per_source)}``
        write_empty_scenarios: within a chunk directory that exists, also
            write header-only files for scenarios with no sources there. Keeps
            all 8 files present so downstream globs never hit a missing path.
        create_empty_chunks: also create directories for bands where NO
            scenario has sources. Off by default -- with ~1087 bands and a
            few hundred sources most bands are empty, and thousands of empty
            directories on Lustre is a real cost for zero benefit.
    """
    n_bands = len(edges) - 1
    occupancy = np.zeros(n_bands, dtype=int)

    # Which bands are occupied by ANY scenario -> which directories to create.
    per_file_idx = {}
    for name, (_hdr, _lines, idx) in sources.items():
        per_file_idx[name] = idx
        occupancy += np.bincount(idx, minlength=n_bands)

    bands_to_write = (range(n_bands) if create_empty_chunks
                      else np.flatnonzero(occupancy))

    for b in bands_to_write:
        chunk_dir = out_root / CHUNK_DIR_FMT.format(int(b))
        if not dry_run:
            chunk_dir.mkdir(parents=True, exist_ok=True)

        for name, (header, data_lines, idx) in sources.items():
            rows = [data_lines[i] for i in np.flatnonzero(idx == b)]
            if not rows and not write_empty_scenarios:
                continue
            if dry_run:
                continue
            with open(chunk_dir / name, "w") as fh:
                fh.write(header + "\n")
                for r in rows:
                    fh.write(r + "\n")

    return occupancy


def write_manifest(path: Path, edges: np.ndarray, occupancy: np.ndarray,
                   per_scenario: dict[str, np.ndarray]) -> None:
    """Per-band bounds, footprint, padded data window, and source counts."""
    pad = band_padding(edges)
    names = sorted(per_scenario)
    cols = (["band", "f_lo_hz", "f_hi_hz", "width_hz", "N_at_top",
             "pad_hz", "window_lo_hz", "window_hi_hz", "n_total"]
            + [f"n_{Path(n).stem}" for n in names])

    with open(path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for b in range(len(edges) - 1):
            lo, hi = edges[b], edges[b + 1]
            row = [
                b, f"{lo:.12e}", f"{hi:.12e}", f"{hi - lo:.12e}",
                n_at(hi), f"{pad[b]:.12e}",
                f"{lo - pad[b]:.12e}", f"{hi + pad[b + 1]:.12e}",
                int(occupancy[b]),
            ] + [int(per_scenario[n][b]) for n in names]
            fh.write(",".join(str(v) for v in row) + "\n")


# ---------------------------------------------------------------------------
# 5. DRIVER
# ---------------------------------------------------------------------------

def run(f0_dir: Path, output_dir: Path, real_name: str, real_number: str,
        *, create_empty_chunks: bool = False, dry_run: bool = False) -> None:
    edges = build_band_edges()
    print(describe_grid(edges))
    print()

    files = find_population_files(f0_dir, real_name)
    print(f"{len(files)} scenario file(s) for realization {real_name!r}:")

    sources, per_scenario = {}, {}
    n_bands = len(edges) - 1
    for p in files:
        header, lines, f0 = read_population(p)
        idx = assign_bands(f0, edges)
        sources[p.name] = (header, lines, idx)
        per_scenario[p.name] = np.bincount(idx, minlength=n_bands)
        print(f"   {p.name}: {len(lines):6d} sources, "
              f"f0 {f0.min():.6e} .. {f0.max():.6e} Hz, "
              f"{np.unique(idx).size} band(s) occupied")

    out_root = output_dir / REALIZATION_DIR_FMT.format(real_number)
    if not dry_run:
        out_root.mkdir(parents=True, exist_ok=True)

    occupancy = write_chunks(
        sources, edges, out_root,
        create_empty_chunks=create_empty_chunks, dry_run=dry_run,
    )

    if not dry_run:
        np.save(out_root / "band_edges.npy", edges)
        write_manifest(out_root / "band_manifest.csv", edges,
                       occupancy, per_scenario)

    # PER-SCENARIO occupancy, reported per file rather than pooled: each
    # scenario is an independent draw and they are never analysed together.
    # This is job-sizing information -- `max` is the largest number of sources
    # any single chunk file will contain, which is what bounds the per-chunk
    # cost downstream.
    print()
    print(f"bands total        : {n_bands}")
    print(f"chunk directories  : {int((occupancy > 0).sum())}")
    print()
    print(f"{'scenario':<52} {'sources':>8} {'chunks':>7} {'med':>6} {'max':>6}")
    for name in sorted(per_scenario):
        c = per_scenario[name]
        occ = c[c > 0]
        print(f"{name:<52} {int(c.sum()):8d} {occ.size:7d} "
              f"{np.median(occ) if occ.size else 0:6.1f} "
              f"{occ.max() if occ.size else 0:6d}")
    print()
    print("  chunks = chunk files this scenario contributes to")
    print("  med/max = sources per chunk file (max bounds per-chunk cost)")
    print(f"\n{'[dry run] would write' if dry_run else 'wrote'} -> {out_root}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--f0-dir", type=Path, required=True,
                    help="directory holding the pop_for_search .dat files "
                         "(your undefined `f0_info`)")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--real-name", required=True,
                    help="realization token as it appears in the filename")
    ap.add_argument("--real-number", required=True,
                    help="number for the Realization_{N} directory")
    ap.add_argument("--create-empty-chunks", action="store_true",
                    help="also create directories for bands with no sources")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be written, touch nothing")
    a = ap.parse_args(argv)

    run(a.f0_dir, a.output_dir, a.real_name, a.real_number,
        create_empty_chunks=a.create_empty_chunks, dry_run=a.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())

# python population_chunker.py --f0-dir /expanse/lustre/projects/umn
# 131/vgupta1/GBGPU/Triples_on_Erebor/Four_Year/injection_with_snr_triples/ --output-dir /expanse/lustre/projects/umn131/vgupta1/Sta
# ge_2/SearchPipeline/ChunkedPopulations/ --real-name s442 --real-number 2 