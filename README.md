# Predicting Real-life Drinking Scenarios through a Physiological Digital Twin Incorporating Secondary Alcohol Markers

<!-- <a href="">
	<img src="./article-frontpage.png" alt="article-frontpage" width="50%">
</a> -->

This repository contains the code for the model developed in the publication titled \"Predicting Real-life Drinking Scenarios through a Physiological Digital Twin Incorporating Secondary Alcohol Markers\".

The model describe the appearance and elimination of alcohol in blood [mg/dL] and the profiles of the secondary markers of alcohol consumption; urine alcohol concentration (UAC), ethyl glucuronide (EtG), and ethyl sulphate (EtS).

## The model

The model files used to generate the results are available in `./models`, with the primary model being `./models/alcohol_model.txt` ([available here](https://github.com/Podde1/alcohol-secondary-metabolites/blob/main/models/alcohol_model.txt)). These files contain the model equations in a plain text format.

## Different implementations

The Python implementation was implemented using a custom toolbox inspired by the IQM tools. The SUND (SimUlation of Nonlinear Dynamic models) toolbox is available through [PyPI](https://pypi.org/project/sund/) and the documentation can be found [here](https://isbgroup.eu/sund-toolbox/). 

To set up all needed dependencies we recommend the python package manager [uv](https://docs.astral.sh/uv/), see the [installation instructions](https://docs.astral.sh/uv/#installation).

The SUND toolbox is built around a modular object-oriented approach, where models have outputs and inputs, which can come from other models or what we call "activities". In this project, the activities correspond to the drinks, meals, and urination.

We provide three different ways of generating the results and presented figures in the publication.

### uv
First, we recommend using uv. Once [installed](https://docs.astral.sh/uv/#installation), you can simply recreate the project environment from the `uv.lock` and `pyproject.toml` by running:  

```bash
uv sync
```

Thereafter, you can generate the the figures by running: 

```bash
uv run main.py
```

### pip
Secondly, we also provided a raw requirement file `requirements.txt`, which sets up the environment using the following command:

```bash 
pip install -r requirements.txt
```

Note that a version of python>=3.11 needs to be installed with pip included for this alternative installation method.

Thereafter, you can generate the the figures by running: 

```bash
python main.py
```

### notebook
Thirdly, we also include a python notebook that contains the results of the article. 

## How to cite

If you use this model, please cite as:

```text
Podéus, H., Simonsson, C., Jakobsson, G., Kronstrand, R., Nyman, E., Lövfors, W. & Cedersund, G. A digital twin framework for forensic reconstruction of alcohol intake via fast and slow metabolite kinetics. Sci. Rep. 16, 9336 (2026). https://doi.org/10.1038/s41598-026-44093-4
```

Or use the following bibtex entry:

```bibtex
@article{podeus2026digital,
  title   = {A digital twin framework for forensic reconstruction of alcohol intake via fast and slow metabolite kinetics},
  author  = {Pod{\'e}us, Henrik and Simonsson, Christian and Jakobsson, Gerd and Kronstrand, Robert and Nyman, Elin and L{\"o}vfors, William and Cedersund, Gunnar},
  journal = {Scientific Reports},
  volume  = {16},
  number  = {1},
  pages   = {9336},
  year    = {2026},
  doi     = {10.1038/s41598-026-44093-4},
  url     = {https://doi.org/10.1038/s41598-026-44093-4}
}
```

## Project navigation

This section briefly describes the repository layout and where to find the most important code, data, models, and results used to produce the figures and analyses in the paper.

- `main.py` — Primary entry point used to reproduce figures and results programmatically. It ties together data loading, model setup, simulation, parameter estimation, sensitivity analysis, and plotting.
- `notebook_figures.ipynb` — Jupyter notebook that contains an alternative, interactive workflow for reproducing figures.
- `pyproject.toml` / `requirements.txt` — Project dependency manifests. Use `uv sync` (preferred) or `pip install -r requirements.txt` to set up the environment.
- `data/` — Experimental datasets used by the project. Main files:
    - `data/data.json` — All experimental entries (inputs, observables, meta data, plotting variables).
    - `data/data_hip_flask_scenarios.json` — Additional scenario definitions.
- `models/` — Model definitions (plain text). The main model is `models/alcohol_model.txt`. Previous model variants are in `models/Previous Models/`.
- `functions/` — Reusable utility and toolbox code used across scripts and the notebook. Important files:
    - `format_json.py` — Helpers for formatting JSON outputs.
    - `sim_functions.py` — Simulation helpers.
    - `plot_functions.py` — Plotting utilities.
    - `opt_functions.py` — Optimization-related helpers.
    - `utils.py` — Miscellaneous utility functions.
- `methods/` — Higher-level experiment and plotting helpers used to prepare inputs and generate publication figures.
    - `plotting.py` — Packages input arguments to the plotting functions.
    - `prepare_optimizer_arguments.py` — Assigns and harmonizes variables between the parameter estimation, and sensitivity methods. Declare variables like `N_OPTIMIZATIONS`, `MAX_ITER`, `PRINT_ITERATIONS` etc. to govern the analysis behavior.
    - `print_costs.py` — Loads the best parameters, formats data, and calls the objective function to find the cost value for the estimation and validation data.
    - `setup.py` — Installs and loads the model, loads the data, sets up the simulation objects, finds the chi-square limits, and define parameters that should be have fixed or strict bounds during parameter estimation.
- `results/`, `results_PPL/`, `results_PI/` — Output folders where simulation and optimization results are stored. Use these directories to inspect saved runs and parameter estimates.

## The structure of the experimental data

All of the data used in the work is collected in the `./data/data.json` file. Each entry in the JSON file corresponds to a single experiment (where we define a single experiments as giving a set of input and then measuring the outcome). This means that many experiments could originate from the same original publication. For all entries in the JSON file, we have defined the inputs to our model, the observables, and some additional meta information such as the DOI, and drink information. 

For the inputs, we define the value of the input at `t` to the corresponding value of `f`. We use `t = -Infinity` to highlight what the value of an input would be before any stimulation starts (as there needs to be one additional f-value compared to t-values for piecewise-constant functions).

The experimental data is contained in the `Observables` field. An observable will contain `Time`, `Mean` and `SEM` fields with the corresponding values. If available, it could also contain individual measurement points in the `Points` field. An observable can also contain additional information, such as information for the plotting that will be stored in the `plotting_info` field - which in turn contains multiple plotting settings such as `ylim`, `xlim`, or `fig`.

An entry can look like this: 

```JSON
	"Kronstrand_Low_Whiskey": {
        "meta": {
            "info": {
                "weight": 73.225,
                "age": 28.8,
                "sex": "4M, 1F",
                "height": 1.728,
                "n": 5
            },
            "volume": [0.89769, 0.057207],
            "time": [60, 15],
            "conc": [5.2, 40],
            "kcal": [116.54, 0],
            "doi": "10.1016/j.forsciint.2018.11.014"
        },
        "input": {
            "EtOH_conc": {
                "t": [-Infinity, 0, 10, 15, 25, 30, 40, 45, 55, 120, 135],
                "f": [0, 5.2, 0, 5.2, 0, 5.2, 0, 5.2, 0, 20, 0],
                "type": "piecewise_constant"
            },
            "vol_drink_per_time": {
                "t": [-Infinity, 0, 10, 15, 25, 30, 40, 45, 55, 120, 135],
                "f": [0, 0.0258361216730038, 0, 0.0258361216730038, 0, 0.0258361216730038, 0, 0.0258361216730038, 0, 0.0084431770173215, 0],
                "type": "piecewise_constant"
            },
            "kcal_liquid_per_vol": {
                "t": [-Infinity, 0, 10, 15, 25, 30, 40, 45, 55, 120, 135],
                "f": [0, 129.82, 0, 129.82, 0, 129.82, 0, 129.82, 0, 200, 0],
                "type": "piecewise_constant"
            },
            "kcal_solid": {
                "t": [-Infinity, 0.00000001, 60, 180, 210],
                "f": [0, 300, 0, 500, 0],
                "type": "piecewise_constant"
            },
            "weight": {
                "f": 79.94,
                "type": "constant"
            },
            "height": {
                "f": 1.709,
                "type": "constant"
            },
            "sex": {
                "f": 1,
                "type": "constant"
            },
            "age": {
                "f": 29,
                "type": "constant"
            },
            "urinate": {
                "t": [-Infinity, 30.01, 31, 60.01, 61, 90.01, 91, 120.01, 121, 180.01, 181, 240.01, 241, 300.01, 301, 360.01, 361, 420.01, 421],
                "f": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
                "type": "piecewise_constant"
            }
        },
        "Observables": {
            "EtOH": {
                "Time": [0, 30, 60, 75, 90, 105, 120, 135, 150, 165, 180, 210, 240, 270, 300, 360, 420],
                "Mean": [0, 17.23361303, 29.40683047, 34.05081792, 34.81712348, 33.94181126, 32.52609583, 37.95167675, 49.79512799, 52.54302598, 51.09096271, 48.24574583, 41.82647169, 35.31333262, 28.42874732, 18.57184818, 11.83800107],
                "SEM": [Infinity, 6.356789169, 5.738541197, 5.337996116, 4.331573592, 4.022584003, 3.782249208, 4.724469225, 6.681895207, 6.053654349, 5.849667397, 4.202724769, 3.651956197, 3.312817656, 3.22736024, 5.75174784, 4.917209202],
                "Unit": "mg/dL",
                "plotting_info": {
                    "fig": 2,
                    "subplot_idx": 1,
                    "shape": [6, 4],
                    "plot_colors": [
                        [0, 0, 255],
                        [0, 0, 0],
                        [0, 0, 0]
                        ],
                    "marker": "o",
                    "title": "Whiskey",
                    "xlabel": "Time (minutes)",
                    "ylabel": "BAC (mg/dL)",
                    "label": "",
                    "ylim": [0, 80],
                    "xlim": [0, 450],
                    "num_yticks": 3
                }
            },
            "UAC": {
                "Time": [0, 30, 60, 90, 120, 180, 240, 300, 360, 420],
                "Mean": [0, 17.21870252, 32.55689155, 51.22030581, 47.1626326, 61.9495991, 63.28521402, 47.35960321, 30.11415383, 21.76018412],
                "SEM": [Infinity, 6.371699682, 6.128313277, 5.273803065, 4.838858101, 5.610530478, 5.791986912, 5.889486605, 6.009000711, 8.9183699],
                "Unit": "mg/dL",
                "plotting_info": {
                    "fig": 2,
                    "subplot_idx": 13,
                    "shape": [6, 4],
                    "plot_colors": [
                        [0, 0, 255],
                        [0, 0, 0],
                        [0, 0, 0]
                        ],
                    "marker": "o",
                    "title": "",
                    "xlabel": "Time (minutes)",
                    "ylabel": "UAC (mg/dL)",
                    "label": "",
                    "ylim": [0, 100],
                    "xlim": [0, 450],
                    "num_yticks": 3
                }
            }
        }
    }
```