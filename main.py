# %% Import packages
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from functions.sim_functions import collect_PPL_uncertainty
from functions.utils import extract_max_min_param_values

from methods.print_costs import print_costs
from methods.plotting import plot_results
from methods.prepare_optimizer_arguments import prepare_optimizer_arguments
from methods.setup import setup_model_and_data

# %% Define constants
MODEL_NAME =  'alcohol_model'

RUN_IN_PARALLEL = False         # Set to True to run optimizations in parallel
MAX_CORES = 9999                # Set to the maximum number of cores to use for parallel execution

DO_OPT  = False                 # Set to True to run optimization
DO_PI   = False                 # Set to True to run parameter identifiability analysis
DO_PPL  = False                 # Set to True to run prediction profile likelihood analysis
DO_HIPFLASK_PREDICTION = False  # Set to True to run HipFlask prediction
DO_PLOT = True                  # Set to True to plot results

def main():
    # %% Setup model and data
    (model, sims, estimation_data, validation_data, chi2_thresholds,
        fixed_parameters, strict_bounds_parameters) = setup_model_and_data(MODEL_NAME)

    # setup the simulation and data for prediction
    (_, sims_prediction, data_prediction, _, _, _, _) = setup_model_and_data(MODEL_NAME, do_estimation=False)
        
    # Print the starting solution
    print_costs(model, sims, estimation_data, validation_data, chi2_thresholds, status='initial')

    # %% setup before optimization method
    args_list, optimizer_func = prepare_optimizer_arguments(
        model, sims, estimation_data, fixed_parameters, strict_bounds_parameters, 
        chi2_thresholds['estimation'], validation_data, DO_OPT, DO_PI, DO_PPL)
    
    # %% Run the optimization
    if len(args_list)>0:
        if RUN_IN_PARALLEL:
            cores_to_use = min(MAX_CORES, cpu_count())
            
            with Pool(processes=cores_to_use) as p:
                with tqdm(total=len(args_list)) as p_bar:
                    for _ in p.imap_unordered(optimizer_func, args_list):
                        p_bar.update()
        else:
            # Sequential execution
            for args in tqdm(args_list, desc="Optimizations"):
                optimizer_func(args)
    
    # Print the best solution after optimization
    if DO_OPT:
        print_costs(model, sims, estimation_data, validation_data, chi2_thresholds, status='optimized')

    # %% Collect uncertainty
    if DO_PI:
        extract_max_min_param_values(model)
    elif DO_PPL:
        collect_PPL_uncertainty(model, sims, {**estimation_data, **validation_data})
    elif DO_HIPFLASK_PREDICTION:
        collect_PPL_uncertainty(model, sims_prediction, data_prediction, individual=True)
        
    # %% Plot results
    if DO_PLOT:
        plot_results(model, sims, estimation_data, validation_data, sims_prediction, data_prediction)


if __name__ == "__main__":
    main()
