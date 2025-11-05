import sund
from scipy.stats import chi2

from functions.utils import get_dof, load_and_process_data, create_sims_from_data

PRINT_DOF = False

def setup_model_and_data(model_name, do_estimation=True):
    # %% Load and setup model
    sund.install_model(f"./models/{model_name}.txt")
    model = sund.load_model(model_name)

    # %% Load and process data
    if do_estimation:
        ALL_DATA = load_and_process_data("data/data.json", PRINT_DOF)
    else:
        ALL_DATA = load_and_process_data("data/data_hip_flask_scenarios.json", PRINT_DOF)

    # %% split data into estimation data and validation data
    validation_experiments = ["Wang_2022"]
    
    estimation_data = {k:d.copy() for k,d in ALL_DATA.items() if k not in validation_experiments}
    validation_data = {k:d.copy() for k,d in ALL_DATA.items() if k in validation_experiments}
    
    # %% Create simulations
    sims = create_sims_from_data(model, ALL_DATA)

    # %% Calculate chi2 thresholds
    chi2_estimation = chi2.ppf(1-0.05, get_dof(estimation_data))
    chi2_validation = chi2.ppf(1-0.05, get_dof(validation_data))
    chi2_thresholds = {"estimation": chi2_estimation, "validation": chi2_validation}
    
    # %% define parameters that should be fixed or strict during optimization
    fixed_parameters = []
    strict_bounds_parameters = []
    
    return model, sims, estimation_data, validation_data, chi2_thresholds, fixed_parameters, strict_bounds_parameters