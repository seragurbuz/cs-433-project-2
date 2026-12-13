"""Generates the datasets described in config.py.        Run:   python generate.py

One dataset per polarization, in DATASET_ROOT/MATERIAL/<polarization>/ (e.g. Dataset/aSiH/TE/),
with one file per geometry holding all its maps (see ridges/dataset.py).
Steps: 1. read the configuration   2. sample the geometries   3. pick the solver
       4. for each polarization, compute every geometry not computed yet (an interrupted run resumes).
"""
import time
from multiprocessing import Pool
import config
from ridges import backend, dataset, sampling, solvers

_problem = None          # per-process state of the workers
_solver = None
PROGRESS_EVERY = 50      # geometries between two progress lines


def _start_worker(solver_name, polarization, use_gpu):
    global _problem, _solver
    backend.use_gpu(use_gpu)
    _problem, _solver = solvers.Problem(config).only(polarization), solver_name


def _compute(job):
    index, geometry = job
    R, T, R_orders, T_orders, rcwa_wavelengths = _problem.run_safely(_solver, geometry)
    return index, (R[0], T[0], R_orders[0], T_orders[0]), rcwa_wavelengths   # drop the single-polarization axis


def settings(problem, polarization):
    """What defines a dataset: an existing folder is resumed only if all of this is unchanged."""
    return dict(material=config.MATERIAL, polarization=polarization, wavelengths=problem.wavelengths.tolist(),
                angles=problem.angles.tolist(), orders=list(problem.orders), seed=config.SEED,
                n_geometries=config.N_GEOMETRIES, period_nm=list(config.PERIOD_NM), fill_factor=list(config.FILL_FACTOR),
                height_nm=list(config.HEIGHT_NM), min_feature_nm=config.MIN_FEATURE_NM, harmonics=problem.harmonics)


def main():
    """Generate or resume a fixed-index dataset with one file per geometry and polarization."""
    on_gpu = backend.use_gpu(config.USE_GPU)
    problem = solvers.Problem(config)
    geometries = sampling.sample_geometries(config.N_GEOMETRIES, config.PERIOD_NM, config.FILL_FACTOR,
                                            config.HEIGHT_NM, config.MIN_FEATURE_NM, config.SEED)
    print(f"{config.MATERIAL} | {len(geometries)} geometries | {len(problem.wavelengths)} wavelengths x "
          f"{len(problem.angles)} angles | {', '.join(problem.polarizations)} | {'GPU' if on_gpu else 'CPU'}")
    chosen = None                                                           # result of "auto", computed once
    for pol in problem.polarizations:
        out = dataset.folder(config.DATASET_ROOT, config.MATERIAL, pol)
        info = settings(problem, pol)
        previous = dataset.read_info(out)
        if previous:                                                        # resuming an interrupted run
            # N_GEOMETRIES may grow: with the same seed and ranges, the first geometries are unchanged
            grown = previous.get("n_geometries", 0) < config.N_GEOMETRIES
            changed = [key for key in info if previous.get(key) != info[key] and not (key == "n_geometries" and grown)]
            if changed:
                raise SystemExit(f"{out} holds a dataset made with other settings ({', '.join(changed)}). "
                                 "Change DATASET_ROOT or MATERIAL, or empty this folder.")
            solver = previous["solver"]
            print(f"\n{pol}: resuming in {out} with the solver already used: {solver}")
            if grown:                                                       # more geometries: the first ones are kept
                print(f"   extended from {previous['n_geometries']} to {config.N_GEOMETRIES} geometries")
                dataset.save_info(out, dict(previous, n_geometries=config.N_GEOMETRIES), geometries)
        else:
            solver, report = config.SOLVER, None
            if solver == "auto":
                if chosen is None:
                    print("Choosing the solver (reference: RCWA with 121 orders):")
                    chosen = solvers.choose_solver(problem, geometries[:3], config.TOLERANCE)
                solver, report = chosen
            print(f"\n{pol}: solver {solver} -> {out}")
            info = dict(info, geometry_columns=["P_nm", "w_nm", "h_nm"], solver=solver, on_gpu=on_gpu,
                        benchmark=report, material_file=config.MATERIAL_FILE.name)
            dataset.save_info(out, info, geometries)

        names = [dataset.file_name(config.MATERIAL, pol, i, g) for i, g in enumerate(geometries)]
        todo = [(i, g) for i, g in enumerate(geometries) if not (out/names[i]).exists()]
        if len(todo) < len(geometries):
            print(f"   {len(geometries) - len(todo)} geometries already computed, {len(todo)} to go")
        workers = 1 if on_gpu else max(1, config.CPU_WORKERS)
        _start_worker(solver, pol, config.USE_GPU)
        pool = Pool(workers, _start_worker, (solver, pol, False)) if workers > 1 else None
        results = pool.imap(_compute, todo) if pool else map(_compute, todo)
        start, patched = time.perf_counter(), 0
        for done, (i, maps, rcwa_wavelengths) in enumerate(results, 1):
            dataset.save_geometry(out, names[i], info, geometries[i], *maps, rcwa_wavelengths)
            patched += rcwa_wavelengths > 0
            if done % PROGRESS_EVERY == 0 or done == len(todo):
                rate = done/(time.perf_counter() - start)
                print(f"   {done}/{len(todo)} | {rate:.2f} geometries/s | {(len(todo) - done)/rate/60:.1f} min left")
        if pool:
            pool.close()
        computed = dataset.update_quality(out)                             # quality columns of geometries.csv
        print(f"   {pol}: {computed}/{len(geometries)} geometries computed; {patched} needed the RCWA at some "
              "wavelengths (see geometries.csv).")
    print(f"\nFinished. Datasets in {config.DATASET_ROOT/config.MATERIAL}")


if __name__ == "__main__":
    main()
