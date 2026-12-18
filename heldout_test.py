"""Held-out instrument test: how far off does each method get when the bench is not one it was trained for?

The test maps of the "focused" box (simulations, so the true geometry is known) are passed through an instrument
that no model saw during training: Lorentzian blur, offsets of the angle and of the wavelength scales, light lost
at large angles as cos(angle)^p, stray light, an error on the level, and detector noise. Each method then reads the
geometry, and we report the mean |error| on P, w and h. The same test is repeated with one defect at a time, to
see which one hurts which method.

    python heldout_test.py                        dense MLP and flow, the trained models of models/, all tests
    python heldout_test.py --methods dense        one method only (dense, flow)
    python heldout_test.py --methods flow-ideal flow-fixed flow-family flow --seeds 0 1 2
                                                  the four trainings of the flow (flow.py --training ...), three
                                                  seeds each: the flow table of the report (add
                                                  --out heldout_flows.json to keep figures/heldout_test.json)
    python heldout_test.py --seeds 0 1 2          three trainings of each method; the missing ones are trained
                                                  first (the dense MLP takes about 50 min on an RTX 4070 Ti)
    python heldout_test.py --only held-out        some tests only (names as printed in the table)
    python heldout_test.py --maps 50              fewer test maps, to try the script

The dense MLP (mlp_dense.py) is trained on ideal maps of the broad box; it reads a map by a search. The flow
(flow.py) is trained on the focused box with random instruments, which it infers together with the geometry.
Seed 0 uses models/mlp_dense.pt and models/flow.pt; the other seeds and the other trainings of the flow are saved
in models/heldout/. For every flow, the table also gives how often the truth falls inside its 90 % interval.
Writes figures/heldout_test.json (or the file given by --out) and prints one table.
"""
import argparse
import json
import time

import numpy as np
import torch

import flow as flow_module
import helpers
import mlp_dense

NOISE = 0.01
# The instrument of the test. None of its laws is in the training of either model (Lorentzian instead of Gaussian
# blur, cos^p instead of the quadratic drop, wavelength offset), and its settings are drawn independently.
HELD_OUT = dict(lorentzian=True, blur_angle=(0.5, 1.5), blur_wavelength=(3, 8), shift_angle=(-1, 1),
                shift_wavelength=(-2, 2), cos_power=((0.5, 2.0), (0.0, 0.5)), stray=(0, 0.04), level=0.3,
                noise=NOISE)
TESTS = {
    "clean": dict(noise=NOISE),
    "held-out": HELD_OUT,
    # one defect at a time, with the same detector noise
    "lorentzian blur": dict(lorentzian=True, blur_angle=(0.5, 1.5), blur_wavelength=(3, 8), noise=NOISE),
    "angle offset": dict(shift_angle=(-1, 1), noise=NOISE),
    "wavelength offset": dict(shift_wavelength=(-2, 2), noise=NOISE),
    "cos^p loss": dict(cos_power=((0.5, 2.0), (0.0, 0.5)), noise=NOISE),
    "stray light": dict(stray=(0, 0.04), noise=NOISE),
    "level error": dict(level=0.3, noise=NOISE),            # +-30 %
}
MODELS = helpers.ROOT/"models"


def dense_reader(seed, epochs):
    """Loads (or trains) the dense MLP of this seed. Returns read(maps) -> P, w, h [N, 3] in nm."""
    broad = helpers.load_simulations()
    lo, hi = helpers.box_limits(broad["box"])
    maps = torch.tensor(broad["maps"], device=helpers.DEVICE)
    units = torch.tensor(helpers.to_unit(broad["params"], lo, hi), dtype=torch.float32, device=helpers.DEVICE)
    points = mlp_dense.as_points(maps)
    optical = mlp_dense.optical_grid(broad["wavelengths"], broad["angles"])
    i_train, i_val, _ = helpers.split(len(maps))
    path = MODELS/"mlp_dense.pt" if seed == 0 else MODELS/"heldout"/f"mlp_dense_seed{seed}.pt"
    torch.manual_seed(seed)
    model = mlp_dense.ForwardMLP(broad["wavelengths"], broad["angles"]).to(helpers.DEVICE)
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=False)["weights"])
    else:
        print(f"   training the dense MLP, seed {seed} ({path.name} not found)")
        mlp_dense.train(model, units[i_train], points[i_train], units[i_val], points[i_val], optical, epochs=epochs,
                        seed=42 + 1000*seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(weights=model.state_dict(), lo=lo, hi=hi, wavelengths=broad["wavelengths"],
                        angles=broad["angles"]), path)
    model.eval()

    def read(observed):
        found = mlp_dense.search(model, mlp_dense.as_points(observed), units[i_train], points[i_train], optical, lo, hi)
        return dict(value=helpers.from_unit(found.cpu().numpy(), lo, hi))
    return read


FLOWS = {"flow": "infer", "flow-family": "family", "flow-fixed": "fixed", "flow-ideal": "ideal"}


def flow_reader(seed, epochs, training="infer"):
    """Loads (or trains) the flow of this seed and training (see flow.TRAININGS). Returns read(maps) -> posterior
    median and 90 % interval of P, w, h."""
    data = helpers.load_index_simulations("focused")
    lo, hi = helpers.box_limits("focused", 6)
    maps = torch.tensor(data["maps"], device=helpers.DEVICE)
    v = torch.tensor(helpers.to_logit(data["params"], lo, hi), dtype=torch.float32, device=helpers.DEVICE)
    i_train, i_val, _ = helpers.split(len(maps))
    pixel_mean, pixel_std = helpers.pixel_statistics(maps[i_train])
    infer = training == "infer"
    if infer:
        path = MODELS/"flow.pt" if seed == 0 else MODELS/"heldout"/f"flow_seed{seed}.pt"
    else:
        path = MODELS/"heldout"/f"flow_{training}_seed{seed}.pt"
    torch.manual_seed(seed)
    model = flow_module.PosteriorFlow(pixel_mean, pixel_std, dim=12 if infer else 6).to(helpers.DEVICE)
    saved = torch.load(path, weights_only=False) if path.exists() else None
    if saved is not None:
        trained = saved.get("training", "infer" if saved.get("infer_instrument") else "fixed")
        if saved.get("box") != "focused" or trained != training:
            raise SystemExit(f"{path} was not trained on the focused box with --training {training}")
    if saved is not None:
        model.load_state_dict(saved["weights"])
    else:
        print(f"   training the flow ({training}), seed {seed} ({path.name} not found)")
        flow_module.train(model, maps[i_train], v[i_train], maps[i_val], v[i_val], training, epochs)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(weights=model.state_dict(), lo=lo, hi=hi, box="focused", training=training,
                        infer_instrument=infer,
                        wavelengths=data["wavelengths"], angles=data["angles"]), path)

    def read(observed):
        filled = torch.where(torch.isnan(observed), pixel_mean, observed)       # missing pixels: mean map
        samples = helpers.from_logit(flow_module.posterior(model, filled)[..., :6], lo, hi)[..., :3]
        low, high = np.percentile(samples, [5, 95], 1)
        return dict(value=np.median(samples, 1), low=low, high=high)
    return read


def main(methods, seeds, only, n_maps, dense_epochs, flow_epochs, out_name="heldout_test.json"):
    focused = helpers.load_index_simulations("focused")
    i_test = helpers.split(len(focused["maps"]))[2][:n_maps]
    clean = torch.tensor(focused["maps"][i_test], device=helpers.DEVICE)
    truth = focused["params"][i_test][:, :3]
    tests = {name: TESTS[name] for name in (only or TESTS)}
    observed = {}
    for k, (name, settings) in enumerate(tests.items()):          # the same maps for every method and seed
        torch.manual_seed(7 + k)
        observed[name] = helpers.process_maps(clean, **settings)
    measured = torch.tensor(helpers.load_measurement(), device=helpers.DEVICE)[None]
    print(f"{len(i_test)} test maps of the focused box, tests: {', '.join(tests)}")

    results = {}
    for method in methods:
        for seed in seeds:
            start = time.time()
            reader = (dense_reader(seed, dense_epochs) if method == "dense"
                      else flow_reader(seed, flow_epochs, FLOWS[method]))
            entry = {}
            for name, maps in observed.items():
                out = reader(maps)
                entry[name] = dict(error=np.abs(out["value"] - truth).mean(0).tolist())
                if "low" in out:
                    entry[name]["coverage90"] = ((truth >= out["low"]) & (truth <= out["high"])).mean(0).tolist()
                print(f"   {method:11s} seed {seed}  {name:18s} mean |error| P, w, h = "
                      + " / ".join(f"{e:5.1f}" for e in entry[name]["error"]) + " nm", flush=True)
            entry["measured sample"] = reader(measured)["value"][0].tolist()
            print(f"   {method:11s} seed {seed}  measured sample: "
                  + ", ".join(f"{n} {v:.0f}" for n, v in zip("Pwh", entry["measured sample"]))
                  + f" nm   ({time.time() - start:.0f} s)", flush=True)
            results[f"{method} seed {seed}"] = entry

    print(f"\nMean |error| on P / w / h in nm, average over seeds {', '.join(map(str, seeds))}"
          f" ({len(i_test)} test maps)")
    header = f"{'test':20s}" + "".join(f"{m:>24s}" for m in methods)
    print(header + "\n" + "-"*len(header))
    for name in tests:
        row = f"{name:20s}"
        for method in methods:
            error = np.mean([results[f"{method} seed {s}"][name]["error"] for s in seeds], 0)
            row += f"{' / '.join(f'{e:.1f}' for e in error):>24s}"
        print(row)
    row = f"{'measured sample':20s}"
    for method in methods:
        value = np.mean([results[f"{method} seed {s}"]["measured sample"] for s in seeds], 0)
        row += f"{', '.join(f'{e:.0f}' for e in value):>24s}"
    print(row)
    for method in methods:
        if method in FLOWS:
            print(f"{method}, truth inside the 90 % interval (P / w / h): " + "; ".join(
                f"{name} " + " / ".join(f"{100*c:.0f}" for c in np.mean(
                    [results[f"{method} seed {s}"][name]["coverage90"] for s in seeds], 0)) + " %" for name in tests))

    path = helpers.ROOT/"figures"/out_name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(dict(n_maps=len(i_test), tests={k: str(v) for k, v in tests.items()},
                                    results=results), indent=1))
    print(f"results: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--methods", nargs="+", default=["dense", "flow"], choices=["dense", *FLOWS])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--only", nargs="+", choices=list(TESTS), metavar="TEST", help=", ".join(TESTS))
    parser.add_argument("--maps", type=int, default=None, help="number of test maps (default: all 300)")
    parser.add_argument("--dense-epochs", type=int, default=mlp_dense.EPOCHS)
    parser.add_argument("--flow-epochs", type=int, default=flow_module.EPOCHS)
    parser.add_argument("--out", default="heldout_test.json", help="file written in figures/")
    a = parser.parse_args()
    main(a.methods, a.seeds, a.only, a.maps, a.dense_epochs, a.flow_epochs, a.out)
