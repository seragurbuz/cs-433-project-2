"""All user choices are here. Nothing else needs to be edited to generate a dataset."""
import os
from pathlib import Path

ROOT = Path(__file__).parent             # the simulator folder; paths do not depend on where the script is launched

# --- Ridge material ---------------------------------------------------------------------------
# One dataset per (material, polarization): results go to DATASET_ROOT/MATERIAL/<TE or TM>/.
# The material is "aSiH" unless the environment variable RIDGE_MATERIAL names another one of MATERIAL_FILES, e.g.
#   PowerShell:  $env:RIDGE_MATERIAL = "TiO2"; .venv\Scripts\python.exe simulator\generate.py
# For a new material, add its index file to materials/ and a line to MATERIAL_FILES.
MATERIAL_FILES = {                                     # name used for the folder and the figures -> index file
    "aSiH": "aSi-H.txt",                               # our a-Si:H (wavelength in nm, n, k)
    "TiO2": "TiO2_Siefke2016.txt",                     # literature ALD TiO2 film (Siefke et al. 2016), not measured
}                                                      # on our films: replace it by our own ellipsometry when available
MATERIAL = os.environ.get("RIDGE_MATERIAL", "aSiH")
if MATERIAL not in MATERIAL_FILES:
    raise SystemExit(f"RIDGE_MATERIAL={MATERIAL!r} is not one of {sorted(MATERIAL_FILES)} (see config.py)")
MATERIAL_FILE = ROOT/"materials"/MATERIAL_FILES[MATERIAL]   # columns: wavelength (nm), n, k

# --- What is computed -------------------------------------------------------------------------
WAVELENGTHS_NM = (500.0, 1700.0, 601)   # (start, stop, number of points): 2 nm step
ANGLES_DEG     = (0.0, 80.0, 81)          # (start, stop, number of points): 1 deg step; angle of incidence in air,
                                          # in the plane perpendicular to the ridges
POLARIZATIONS  = ("TE", "TM")             # TE: E along the ridges; TM: H along the ridges. One folder each.
DIFFRACTION_ORDERS = "propagating"        # orders n stored separately, with kx_n = kx + 2 pi n / P (for theta > 0,
                                          # order -1 is the first to appear). "propagating": every order that
                                          # propagates somewhere on the grid (here -2, -1, 0, +1), so the stored
                                          # orders add up to R and T; or an explicit tuple such as (-1, 0, 1)

# --- Randomly sampled geometries --------------------------------------------------------------
N_GEOMETRIES = 5000                       # can be increased later: the existing geometries are kept
SEED         = 0                          # same seed -> same geometries for every material and polarization
PERIOD_NM    = (200.0, 1000.0)             # period P
FILL_FACTOR  = (0.20, 0.80)               # w / P
HEIGHT_NM    = (100.0, 1200.0)             # ridge thickness h
MIN_FEATURE_NM = 60.0                     # minimum width of the ridge AND of the groove (fabrication)

# --- Solver -----------------------------------------------------------------------------------
SOLVER   = "modal"      # "modal" (fast); "rcwa"; or "auto": times both and keeps the fastest accurate one
USE_GPU  = True         # uses cupy if available, otherwise falls back to the CPU without error
TOLERANCE = 1e-3        # accepted error on R and T, at the 99th percentile (used by "auto" and check.py)
MODAL_HARMONICS = 30    # modal solver: 2*30 + 1 = 61 modes (converged to < 1e-3 over 500-1700 nm, 0-80 deg)
RCWA_HARMONICS  = 60    # RCWA solver:  2*60 + 1 = 121 orders (reference; used if a modal root is not found)
CPU_WORKERS = 4         # parallel processes on CPU (ignored on GPU)
GPU_MEMORY_MB = 6000    # GPU memory used per batch by the modal solver: larger is faster (2000 -> 7000: -25%), but
                        # keep it well below the free GPU memory, or Windows spills to RAM and it gets ~20x slower

# --- Files ------------------------------------------------------------------------------------
DATASET_ROOT = ROOT.parent/"Dataset"             # one file per geometry; an interrupted run resumes where it stopped
