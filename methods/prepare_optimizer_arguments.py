import random

from functions.utils import setup_OPT, setup_PI, setup_PPL
from functions.opt_functions import optimize, optimize_PI, optimize_PPL

# define global variables to used in the script
N_OPTIMIZATIONS = 1
MAX_ITER = 300
INIT_POP_SIZE = 500

PRINT_ITERATIONS = True              # whether to print the iterations of the optimization
PERTURBATION_RATIO = 0.3             # ratio of perturbation for the optimization
DIFFERENTIAL_EVOLUTION_RATIO = 0.7   # ratio for differential evolution in the optimization

DIRECTION = [1, -1]                  # 1 = minimization, -1 = maximization

# Helper function to create task arguments for optimization
def create_task_args(sims, data, model, fixed_params, strict_params, chi2_limit=None,
                    direction=None, exp=None, obs=None, time=None):
    
    """
    Helper function to create task arguments for optimization.
    """
    
    args = {
        "data": data,
        "fixed_params": fixed_params,
        "model": model,
        "sims": sims,
        "strict_params": strict_params,
        "de_ratio": DIFFERENTIAL_EVOLUTION_RATIO,
        "max_iter": MAX_ITER,
        "perturbation_ratio": PERTURBATION_RATIO,
        "pop_size": INIT_POP_SIZE,
        "print_iter": PRINT_ITERATIONS,
    }
    
    # if arguments are provided
    if chi2_limit: args['chi2_limit'] = chi2_limit
    if direction:  args['direction']  = direction
    if exp:        args['exp']        = exp
    if obs:        args['obs']        = obs
    if time:       args['time']       = time
    
    return args


# Function to prepare optimizer arguments
def prepare_optimizer_arguments(model, sims, estimation_data, fixed_parameters, strict_bounds_parameters, chi2_limit,
                                validation_data, do_opt, do_pi, do_ppl):
    
    args_list = []
    optimizer_func = None
    
    if do_pi:
        res_PI_folder_name = "./results_PI"
        setup_PI(model, res_PI_folder_name)
        while len(args_list) < N_OPTIMIZATIONS:
            for dir in DIRECTION:
                args_list.append(
                    create_task_args(
                        sims, estimation_data, model, fixed_parameters, strict_bounds_parameters, 
                        chi2_limit, dir))
        
        optimizer_func = optimize_PI

    elif do_ppl:
        ALL_DATA_PPL, PPL_combinations = setup_PPL(
            model, sims, {**estimation_data, **validation_data}, chi2_limit, validation_data.keys())
        shuffled_PPL_items = list(PPL_combinations.items())
        random.shuffle(shuffled_PPL_items)
        
        if len(PPL_combinations) > 0:
            while len(args_list) < N_OPTIMIZATIONS:
                for _, PPL_opt in PPL_combinations.items():
                    for dir in DIRECTION:
                        args_list.append(
                            create_task_args(
                                sims, ALL_DATA_PPL, model, fixed_parameters, strict_bounds_parameters, 
                                chi2_limit, direction=dir, exp=PPL_opt["k_exp"], obs=PPL_opt["k_obs"], 
                                time=PPL_opt["Time"]))
        
        optimizer_func = optimize_PPL

    elif do_opt:
        res_folder_name = "./results"
        setup_OPT(model, res_folder_name)
        args = create_task_args(
            sims, estimation_data, model, fixed_parameters, strict_bounds_parameters)

        args_list.extend([args.copy() for _ in range(N_OPTIMIZATIONS)])
        optimizer_func = optimize
    
    return args_list, optimizer_func