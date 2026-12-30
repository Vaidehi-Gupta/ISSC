import argparse
import os
import sys
 
from search_settings import get_settings
from search_pipeline import SearchPipeline
 
 
def build_settings(scenario: str, realization: int, name: str) -> dict:
    settings = get_settings()
 
    main_dir = settings["dir_info"]["main_dir"]
    dir_info = settings["dir_info"]
    # ---- one realization -------------------------------------
    pop_dir = dir_info["population_directory"][0]
    out_dir = dir_info["search_output_dir"][0]

    if not os.path.isdir(pop_dir):
        sys.exit(f"population directory does not exist: {pop_dir}")
    if not os.path.exists(os.path.join(pop_dir, "band_edges.npy")):
        sys.exit(f"band_edges.npy missing in {pop_dir} -- run population_chunker.py first")
 
    dir_info = dict(settings["dir_info"])
    dir_info["population_directory"] = pop_dir
    dir_info["search_output_dir"] = out_dir          # SearchPipeline.get_out_fp reads this key
 
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(main_dir, "ChunkedSearch/Status_files"), exist_ok=True)
 
    # ---- flatten the sampler settings ------------------------------------
    # SearchPipeline does setattr for every key, so it needs nwalkers/ntemps/
    # data_length/nsteps/... at the top level, not nested under "search_settings".
    sampler_settings = dict(settings["sampler_settings"]["search_settings"])
    sampler_settings["ngroups_max"] = int(sampler_settings.pop("ngroups_max"))
 
    # ---- real_map keys must be strings -----------------------------------
    # realization_number is parsed out of the directory name, so it is a str.
    real_map = {str(k): v for k, v in settings["real_map"].items()}
    if str(realization) not in real_map:
        sys.exit(f"realization {realization} not in real_map ({sorted(real_map)})")
 
    # ---- waveform kwargs -------------------------------------------------
    # N is set per chunk from the band grid, so the placeholder None must not
    # reach LogLikeFn or the template generator.
    waveform_kwargs = {k: v for k, v in settings["waveform_kwargs"].items()
                       if not (k == "N" and v is None)}
 
    return dict(
        real_map=real_map,
        dir_info=dir_info,
        waveform_kwargs=waveform_kwargs,
        verbose=settings["verbose"],
        sampler_settings=sampler_settings,
        snr_cut_info=settings["snr_cut_info"],
    )
 
 
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", required=True,
                   help="scenario token as it appears in the .dat filename, e.g. B2")
    p.add_argument("--realization", type=int, required=True,
                   help="realization number, i.e. the N in Realization_N")
    p.add_argument("--gpu", type=int, default=None,
                   help="GPU index; omit to run on CPU (slow, for debugging only)")
    p.add_argument("--name", default="base", choices=["base", "third"],
                   help="which template searches the data (default: base)")
    a = p.parse_args(argv)
 
    settings = build_settings(a.scenario, a.realization, a.name)
 
    print(f"scenario    : {a.scenario}")
    print(f"realization : {a.realization} "
          f"({settings['real_map'][str(a.realization)]})")
    print(f"template    : {a.name}")
    print(f"gpu         : {a.gpu}")
    print(f"population  : {settings['dir_info']['population_directory']}")
    print(f"output      : {settings['dir_info']['search_output_dir']}")
    print(f"ngroups     : {settings['sampler_settings']['ngroups_max']}, "
          f"ntemps {settings['sampler_settings']['ntemps']}, "
          f"nwalkers {settings['sampler_settings']['nwalkers']}, "
          f"data_length {settings['sampler_settings']['data_length']}")
    print()
 
    # SearchPipeline builds the sampler and runs the whole thing from __init__.
    SearchPipeline(a.gpu, a.name, settings, a.scenario)
    return 0
 
 
if __name__ == "__main__":
    sys.exit(main())
 