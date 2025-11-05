import copy
import datetime
import json
import os
import random
import sys
import time
from contextlib import contextmanager
from json import JSONEncoder

import numpy as np
from functions.sim_functions import f_cost, combine_PEth
from functions.utils import load_best_parameters
from scipy.optimize import Bounds, differential_evolution, dual_annealing
from scipy.stats import qmc

ROUNDING_PRECISION = 15 # offset pythons default rounding error of 2.2e-16 when exp()


# Context manager to suppress errors and redirect output
@contextmanager
def silent_errors(stdchannel, dest_filename):
    dest_file = None
    try:
        old_std_channel = os.dup(stdchannel.fileno())
        dest_file = open(dest_filename, 'w')
        os.dup2(dest_file.fileno(), stdchannel.fileno())
        yield
    finally:
        if old_std_channel is not None:
            os.dup2(old_std_channel, stdchannel.fileno())
        if dest_file is not None:
            dest_file.close()


# Custom JSON encoder for numpy arrays
class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)


# Function to reconstruct the full parameter vector from the partial vector
def reconstruct_parameter_vector(p_partial, theta0_constants_log=[], constant_indices=[]):
    # Preallocate the full vector with None
    p_full = [None] * (len(p_partial) + len(constant_indices))
    
    # Fill in the constant values at the specified indices
    for idx, val in zip(constant_indices, theta0_constants_log):
        p_full[idx] = val
    
    # Fill in the optimized values in the remaining positions
    partial_idx = 0
    for i in range(len(p_full)):
        if p_full[i] is None:
            p_full[i] = p_partial[partial_idx]
            partial_idx += 1
    
    return p_full


# Function to calculate the cost in log space
def f_cost_log(p_log, sims, data, model, theta0_constant=[], constant_indices=[]):
    p_full = reconstruct_parameter_vector(p_log, theta0_constant, constant_indices)
    p = np.exp(p_full).round(ROUNDING_PRECISION)
    cost = f_cost(p, sims, data, model)
        
    return cost


# Function to get the indices of parameters to optimize and those that are constant
def get_parameter_indices_to_optimize(model, fixed_parameters=[]):
    parameter_names = model.parameter_names.copy()
    parameter_names += ["ic_PEth_L", "ic_PEth_H"]
    
    constant_indices, optimize_indices = [], []
    
    for idx, pName in enumerate(parameter_names):
        if pName in fixed_parameters:
            constant_indices.append(idx)
        else:
            optimize_indices.append(idx)
            
    return optimize_indices, constant_indices


# Function to get the bounds for the parameters
def get_parameter_bounds(model, theta, optimize_indices, strict_bounds_parameters=[]):

    pNames = model.parameter_names.copy()
    pNames += ["ic_PEth_L", "ic_PEth_H"]
    
    # Setup main parameter bounds
    lb = [np.log(1.0e-5)]*(len(theta))
    ub = [np.log(1.0e5)] *(len(theta))
    
    # Parameter-specific bounds
    param_bounds = {
        "k_PEth"          : (np.log(1e-7), np.log(1e3)),
        "k_PEth_clearance": (np.log(1e-7), np.log(1e3)),
        "k_PEth_bind"     : (np.log(1e-7), np.log(1e3)),
        "k_PEth_release"  : (np.log(1e-7), np.log(1e3)),
        "ic_PEth_L"       : (np.log(12), np.log(347)),
        "ic_PEth_H"       : (np.log(12), np.log(347)),
        "KmADH1"          : (np.log(0.2 * 4.61), np.log(4 * 4.61)),
        "KmCYP2E1"        : (np.log(8 * 4.61), np.log(10 * 4.61)),
        "KmADHSto"        : (np.log(0.6 * 4.61 * 10), np.log(40 * 4.61 * 10)),
        "k_poolOut"       : (np.log(1e-7), None),
        "k_BAC_UAC_scale" : (np.log(0.1), np.log(1)),
        "n_kcal"          : (np.log(0.1), np.log(4)),
    }

    # Apply parameter-specific bounds
    for param, (lower, upper) in param_bounds.items():
        if param in pNames and pNames.index(param) in optimize_indices:
            idx = optimize_indices.index(pNames.index(param))
            if lower is not None:
                lb[idx] = lower
            if upper is not None:
                ub[idx] = upper
    
    # if parameters with strict bounds are provided - lower the allowed parameter space
    lb_original = copy.deepcopy(lb)
    ub_original = copy.deepcopy(ub)

    for param_name in strict_bounds_parameters:
        if param_name in pNames:
            idx = pNames.index(param_name)
            lb[idx] = np.log(np.exp(theta[idx]) * 0.95)
            ub[idx] = np.log(np.exp(theta[idx]) * 1.05)


    # Ensure that none of the stricter/fixed bounds are outside the original bounds
    ub = np.minimum(ub, ub_original)
    lb = np.maximum(lb, lb_original)

    # Return bounds object
    bounds = Bounds(lb, ub)
    return bounds


# Function to convert an object to a JSON string representation
def create_init_pop(theta0_log, bounds, pop_size):
    init = []
    samples_theta0 = int(pop_size*0.1)
    samples_qmc    = int(pop_size*0.9)
    
    # add start guesses close to theta0
    theta_guesses = np.log(np.exp(theta0_log) * np.random.uniform(0.95, 1.05, (samples_theta0, len(theta0_log))))
    init.extend(np.clip(theta_guesses, bounds.lb, bounds.ub)) # make sure guess is within bounds
    
    # add start guesses sampled within the bounds
    sampler = qmc.LatinHypercube(d=len(theta0_log))
    sample = sampler.random(n=samples_qmc)
    sample_scaled = qmc.scale(sample, bounds.lb+1e-3, bounds.ub-1e-3)
    
    init.extend(sample_scaled)
    
    return init


# Function to convert bounds to tuples for dual_annealing
def bounds_to_tuples(lb, ub, len_bounds):
    lb = np.broadcast_to(lb, len_bounds)
    ub = np.broadcast_to(ub, len_bounds)

    lb = [float(x) if x > -np.inf else None for x in lb]
    ub = [float(x) if x < np.inf else None for x in ub]

    return list(zip(lb, ub))


# Function to optimize the parameter values (aka parameter estimation or model training)
def optimize(input_args):
    def callback(x, convergence):
        nonlocal best_f_obj
        cost = f_cost_log(x, sims, data, model, theta0_constant_log, constant_indices)
        
        # if a better solution is found - save temp file
        if cost < best_f_obj:
            best_f_obj = cost
            try:
                p_full = reconstruct_parameter_vector(x, theta0_constant_log, constant_indices)

                with open(temp_filename, 'w') as file:
                    out = {"f": cost, "x": np.exp(p_full).round(ROUNDING_PRECISION)}
                    json.dump(out, file, cls=NumpyArrayEncoder)

            except PermissionError:
                print(f"Permission denied for file '{temp_filename}'. Not saving current solution.")

    def callback_dual_annealing(x, cost, context):
        nonlocal n_iter, best_f_obj
        if print_iterations:
            print(f"dual_annealing step {n_iter}: f(x) = {cost} - pid= {os.getpid()}")
        n_iter+=1
        
        # if a better solution is found - save temp file
        if cost < best_f_obj:
            best_f_obj = cost
            try:
                p_full = reconstruct_parameter_vector(x, theta0_constant_log, constant_indices)
                with open(temp_filename, 'w') as file:
                    out = {"f": cost, "x": np.exp(p_full).round(ROUNDING_PRECISION)}
                    json.dump(out, file, cls=NumpyArrayEncoder)

            except PermissionError:
                print(f"Permission denied for file '{temp_filename}'. Not saving current solution.")


    # set the seed for each process to avoid getting the same random numbers
    np.random.seed(int(time.time()) + os.getpid())

    # unpack input arguments
    data                     = input_args["data"]
    sims                     = input_args["sims"]
    model                    = input_args["model"]
    fixed_parameters         = input_args["fixed_params"]
    strict_bounds_parameters = input_args["strict_params"]
    print_iterations         = input_args["print_iter"]
    
    # assign a temporary filename for saving the current solution
    temp_filename = f"./results/{model.name}/{model.name}-temp-{os.getpid()}.json"
    
    # Determine if differential evolution or dual annealing should be used
    do_differential_evolution = bool(np.random.random_sample() <= input_args["de_ratio"])

    # setup values for optimizing the parameters
    theta0 = load_best_parameters(f"./results/{model.name}", cost_key='f', model=model)
    optimize_indices, constant_indices = get_parameter_indices_to_optimize(model, fixed_parameters)
    
    theta0_log = np.log(list(np.array(theta0)[optimize_indices]))
    theta0_constant_log =  np.log(list(np.array(theta0)[constant_indices]))
    
    # find the starting cost value for use in the callback functions
    best_f_obj = f_cost_log(theta0_log, sims, data, model, theta0_constant_log, constant_indices)
    
    bounds = get_parameter_bounds(model, theta0_log, optimize_indices, strict_bounds_parameters)

    if np.random.random_sample() < input_args["perturbation_ratio"]:
        theta0_log = theta0_log * np.random.uniform(0.95, 1.05, len(theta0_log))

    theta0_log = np.clip(theta0_log, bounds.lb+1e-3, bounds.ub-1e-3)

    args = (sims, data, model, theta0_constant_log, constant_indices)

    if do_differential_evolution:
        print(f'Starting differential_evolution for pid {os.getpid()}')
        init = create_init_pop(theta0_log, bounds, input_args["pop_size"])
        with silent_errors(sys.stderr, os.devnull):
            res = differential_evolution(
                func=f_cost_log, args=args, bounds=bounds,
                x0=theta0_log, disp=print_iterations, 
                maxiter=input_args["max_iter"], callback=callback, 
                init=init)
    else:
        bounds = bounds_to_tuples(bounds.lb, bounds.ub, len(bounds.lb))
        print(f'Starting dual_annealing for pid {os.getpid()}')
        n_iter = 1 # used for printing the current iteration in the dual_annealing callback
        with silent_errors(sys.stderr, os.devnull):
            res = dual_annealing(
                func=f_cost_log, args=args, bounds=bounds,
                x0=theta0_log, maxiter=input_args["max_iter"], 
                callback=callback_dual_annealing)
            
        print(f'Done with dual_annealing for pid {os.getpid()}')

    # Save the final results
    file_name = f"./results/{model.name}/{model.name} ({res['fun']}) - {datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    p_full = reconstruct_parameter_vector(res['x'], theta0_constant_log, constant_indices)
    with open(file_name, "w") as file:
        out = {"f": res['fun'], "x": np.exp(p_full).round(ROUNDING_PRECISION)}
        json.dump(out, file, cls=NumpyArrayEncoder)

    # Remove the temporary file
    try:
        os.remove(temp_filename)
    except FileNotFoundError:
        print(f"Could not remove temporary file '{temp_filename}'. It might have been removed already.")



######################################################
########################  PI  ########################
######################################################

# a objective function for PI that returns cost and sim value at a specific time point
def f_cost_PI_log(p_log, sims, data, model, param_to_optimize_index, value_accepted, limit, direction):

    p = np.exp(p_log).round(ROUNDING_PRECISION)
    cost_agreement = f_cost(p, sims, data, model)

    value = direction*p_log[param_to_optimize_index]

    if cost_agreement > limit:
        value += (np.abs(value) + np.abs(value_accepted)) * (1 + (cost_agreement - limit))

    return value


# Function to find the least tested parameter in the results directory
def find_least_tested_parameter(model_name, direction):
    files = os.listdir(f"./results_PI/{model_name}")
    
    # Find all parameters that have been tested, but ignore those that have already been minimized to 1e-20
    tested = []
    for f in files: 
        if f.endswith(".json"):
            param_name = f.replace(f"{model_name}-",'').split("-")[0]
            if (not any(param_name in file and "e-20" in file for file in files) and direction == 1) or (not any(param_name in file and "e20" in file for file in files) and direction == -1):
                tested.append(param_name)
            else:
                if direction == 1:
                    print(f"Skipping {param_name} as it has already been found to be minimized (1e-20).")
                else:
                    print(f"Skipping {param_name} as it has already been found to be maximized (1e20).")

    min_count = min(map(tested.count, set(tested)))
    least_common_elements = [x for x in set(tested) if tested.count(x) == min_count]

    return random.choice(least_common_elements)


# Function to optimize the parameter values for parameter identifiability (PI)
def optimize_PI(input_args):
    def callback(x, convergence):
        nonlocal best_f_obj
        cost = f_cost_PI_log(x, sims, data, model, param_to_optimize_index, value_accepted, limit, direction)
        
        # if a better solution is found - save temp file
        if cost < best_f_obj:
            best_f_obj = cost
            try:
                with open(temp_filename, 'w') as file:
                    out = {"f": cost, "x": np.exp(x)}
                    json.dump(out, file, cls=NumpyArrayEncoder)
            except PermissionError:
                print(f"Permission denied for file '{temp_filename}'. Not saving current solution.")

    def callback_dual_annealing(x, cost, context):
        nonlocal n_iter, best_f_obj
        if print_iterations:
            print(f"dual_annealing step {n_iter}: f(x) = {cost} - pid= {os.getpid()} - param: {param_name}")
        n_iter+=1
        
        # if a better solution is found - save temp file
        if cost < best_f_obj:
            best_f_obj = cost
            try:
                with open(temp_filename, 'w') as file:
                    out = {"f": cost, "x": np.exp(x)}
                    json.dump(out, file, cls=NumpyArrayEncoder)
            except PermissionError:
                print(f"Permission denied for file '{temp_filename}'. Not saving current solution.")


    # set the seed for each process to avoid getting the same random numbers
    np.random.seed(int(time.time()) + os.getpid())
    
    # unpack input arguments
    data                     = input_args["data"]
    sims                     = input_args["sims"]
    model                    = input_args["model"]
    fixed_parameters         = input_args["fixed_params"]
    strict_bounds_parameters = input_args["strict_params"]
    print_iterations         = input_args["print_iter"]
    direction                = input_args["direction"]
    limit                    = input_args["chi2_limit"]
    
    do_differential_evolution = bool(np.random.random_sample() <= input_args["de_ratio"])

    # Load the overall best parameter set found so far with respect to the agreement to data
    theta_best = load_best_parameters(f"./results/{model.name}", cost_key='f', model=model) # The best parameters found so far with respect to the agreement to data
    theta_best_log = np.log(theta_best)
    
    # Find which parameters to optimize
    param_name = find_least_tested_parameter(model.name, direction)
    temp_filename = f"./results_PI/{model.name}/{model.name}-{param_name}-temp-{os.getpid()}.json"
    
    # Setup values for optimizing the parameters
    param_to_optimize_index = model.parameter_names.index(param_name)
    value_accepted = theta_best_log[param_to_optimize_index]

    # Setup for the optimization
    theta0 = load_best_parameters(f"./results_PI/{model.name}", key=f'-{param_name}-', cost_key='f', model=model, direction=direction)
    theta0_log = np.log(theta0)
    
    # find the starting PI value for use in the callback functions
    best_f_obj = f_cost_PI_log(theta0_log, sims, data, model, param_to_optimize_index, value_accepted, limit, direction)
    
    optimize_indices, _ = get_parameter_indices_to_optimize(model, fixed_parameters)

    bounds = get_parameter_bounds(model, theta0, optimize_indices, strict_bounds_parameters)
    bounds.lb[param_to_optimize_index] = np.log(1e-20) # Relax the bounds for the parameter to optimize
    bounds.ub[param_to_optimize_index] = np.log(1e20) # Relax the bounds for the parameter to optimize

    theta0_log = np.clip(theta0_log, bounds.lb+1e-3, bounds.ub-1e-3)
    args = (sims, data, model, param_to_optimize_index, value_accepted, 
            limit, direction)

    if do_differential_evolution:
        print(f'Starting differential_evolution for pid {os.getpid()}')
        init = create_init_pop(theta0_log, bounds, input_args["pop_size"])
        with silent_errors(sys.stderr, os.devnull):
            res = differential_evolution(
                func=f_cost_PI_log, args=args, bounds=bounds,
                x0=theta0_log, disp=print_iterations, 
                maxiter=input_args["max_iter"], callback=callback, 
                init=init)
    else:
        print(f'Starting dual_annealing for pid {os.getpid()}')
        n_iter = 1 # used for printing the current iteration in the dual_annealing callback
        bounds = bounds_to_tuples(bounds.lb, bounds.ub, len(bounds.lb))
        with silent_errors(sys.stderr, os.devnull):
            res = dual_annealing(
                func=f_cost_PI_log, args=args, bounds=bounds,
                x0=theta0_log, maxiter=input_args["max_iter"], 
                callback=callback_dual_annealing)

    # Save the final results
    optimized_param_value = np.exp(res['x'][param_to_optimize_index])
    file_name = f"./results_PI/{model.name}/{model.name}-{param_name}-({optimized_param_value:e}) - {datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    with open(file_name, "w") as file:
        out = {"f": optimized_param_value, "x": np.exp(res['x'])}
        json.dump(out, file, cls=NumpyArrayEncoder)

    # Remove the temporary file
    try:
        os.remove(temp_filename)
    except FileNotFoundError:
        print(f"Could not remove temporary file '{temp_filename}'. It might have been removed already.")



######################################################
########################  PPL  #######################
######################################################

# a objective function for PPL that returns cost and sim value at a specific time point
def f_cost_PPL(p, sims, D, model, exp_to_optimize, obs_to_optimize, t_to_optimize):    
    
    cost = f_cost(p, sims, D, model)
    
    # If the cost is too large, return immediately - simulation has crashed
    if cost > 1e20:
        return 1e20, cost
    
    try:
        # Proceed only if the simulation has not crashed
        if exp_to_optimize != "Javors_Combined":
            sim = sims[exp_to_optimize]
            idx = sim.feature_names.index(obs_to_optimize)
            PPL_value = sim.feature_values[np.searchsorted(sim.time_vector, t_to_optimize), idx]
        else:
            sim_low = sims["Javors_Low"]
            sim_high = sims["Javors_High"]
            idx = sim_low.feature_names.index('PEth')
            y_sim = combine_PEth(sim_low.feature_values[:, idx], sim_high.feature_values[:, idx])
            PPL_value = y_sim[np.searchsorted(sim_low.time_vector, t_to_optimize)]
    
    except Exception as e:
        # Handle any errors and return a large PPL value
        print(f"Error in {exp_to_optimize}: {e}")
        PPL_value = 1e20
                
    return PPL_value, cost


# objective function for PPL that allows for minimization (direction=1) and maximization (direction=-1)
def f_cost_PPL_log(p_log, sims, data, model, exp_to_optimize, obs_to_optimize, t_to_optimize, value_accepted, limit, direction, theta0_constants_log=[], constant_indices=[]):

    p_full = reconstruct_parameter_vector(p_log, theta0_constants_log, constant_indices)
    try:
        p = np.exp(p_full).round(ROUNDING_PRECISION)
        PPL_value, cost_agreement = f_cost_PPL(p, sims, data, model, exp_to_optimize, obs_to_optimize, t_to_optimize)
        
        # set PPL objective value (if maximization we make the sim value negative to effectively get the biggest possible "-1*positive" value)
        value = direction*PPL_value 
        
        # if the objective value exceeds the limit - add a punishment
        if cost_agreement > limit:
            value += (np.abs(value) + np.abs(value_accepted)) * (1 + (cost_agreement - limit))
    except Exception as e:
        print('we are crashing')
        value = 1e20

    return value


# Function to optimize the parameter values for PPL
def optimize_PPL(input_args):
    def callback(x, convergence):
        nonlocal best_PPL_value
        PPL_value = f_cost_PPL_log(x, sims, data, model, exp_to_optimize, obs_to_optimize, t_to_optimize, value_accepted, limit, direction, theta0_constants_log, constant_indices)
        
        # if a better solution is found - save temp file
        if PPL_value < best_PPL_value:
            best_PPL_value = PPL_value
            try:
                p_full = reconstruct_parameter_vector(x, theta0_constants_log, constant_indices)
                
                # save temporary result
                with open(temp_filename, 'w') as file:
                    out = {"f": PPL_value, "x": np.exp(p_full).round(ROUNDING_PRECISION)}
                    json.dump(out, file, cls=NumpyArrayEncoder)
            except PermissionError:
                print(f"Permission denied for file '{temp_filename}'. Not saving current solution.")

    def callback_dual_annealing(x, PPL_value, context):
        nonlocal n_iter, best_PPL_value # To access and be able to update the iteration number
        if print_iterations:
            print(f"dual_annealing step {n_iter}: f(x) = {PPL_value} - pid= {os.getpid()} - {exp_to_optimize} - {obs_to_optimize} - time value: {t_to_optimize}")
        n_iter+=1
        
        # if a better solution is found - save temp file
        if PPL_value < best_PPL_value:
            best_PPL_value = PPL_value
            try:
                p_full = reconstruct_parameter_vector(x, theta0_constants_log, constant_indices)
                
                # save temporary result
                with open(temp_filename, 'w') as file:
                    out = {"f": PPL_value, "x": np.exp(p_full).round(ROUNDING_PRECISION)}
                    json.dump(out, file, cls=NumpyArrayEncoder)
            except PermissionError:
                print(f"Permission denied for file '{temp_filename}'. Not saving current solution.")


    # set the seed for each process to avoid getting the same random numbers
    np.random.seed(int(time.time()) + os.getpid())
    
    # unpack input arguments
    data                     = input_args["data"]
    sims                     = input_args["sims"]
    model                    = input_args["model"]
    fixed_parameters         = input_args["fixed_params"]
    strict_bounds_parameters = input_args["strict_params"]
    print_iterations         = input_args["print_iter"]
    direction                = input_args["direction"]
    limit                    = input_args["chi2_limit"]
    exp_to_optimize          = input_args["exp"]
    obs_to_optimize          = input_args["obs"]
    t_to_optimize            = input_args["time"]
    
    # check if the time point needs to be optimized
    try:
        with open(f"./results_PPL/{model.name}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}/minimized_maximized/min_max.json", 'r') as f:
            min_max = json.load(f)
            
        if direction == 1 and min_max['minimized'] == True:
            return
        elif direction == -1 and min_max['maximized'] == True:
            return
    except json.JSONDecodeError:
        # there has been an error while saving the file - restore it and assume no progress has been made
        min_max = {"minimized": False, "maximized": False}
        with open(f"./results_PPL/{model.name}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}/minimized_maximized/min_max.json", 'w') as ff:
            json.dump(res, ff, indent=4)
    except Exception as e:
        print(e)
    
    temp_filename = f"./results_PPL/{model.name}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}-temp-{os.getpid()}.json"
    
    # Find what parameters to optimize
    optimize_indices, constant_indices = get_parameter_indices_to_optimize(model, fixed_parameters)

    # Load the best parameters with respect to minimization/maximization of the parameter name "param_name"
    theta0 = load_best_parameters(f"./results_PPL/{model.name}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}", cost_key='f', model=model, direction=direction)
    
    # divide start guess in a part to optimize and a part to remain constant
    theta0_log = np.log(list(np.array(theta0)[optimize_indices]))
    theta0_constants_log =  np.log(list(np.array(theta0)[constant_indices]))

    # set up bounds
    bounds = get_parameter_bounds(model, theta0, optimize_indices, strict_bounds_parameters)

    # make sure that the start guess is within bounds
    theta0_log = np.clip(theta0_log, bounds.lb+1e-3, bounds.ub-1e-3)
    
    # simulate the experiment once to be able to extract the sim value
    value_accepted, _ = f_cost_PPL(theta0, sims, data, model, exp_to_optimize, obs_to_optimize, t_to_optimize)
    
    # find the starting PPL value for use in the callback functions
    best_PPL_value = f_cost_PPL_log(theta0_log, sims, data, model, exp_to_optimize, obs_to_optimize, t_to_optimize, value_accepted, limit, direction, theta0_constants_log, constant_indices)
    
    # package arguments that are to be provided to the objective function
    args = (sims, data, model, exp_to_optimize, obs_to_optimize, t_to_optimize, value_accepted, limit, direction, theta0_constants_log, constant_indices)

    do_differential_evolution = bool(np.random.random_sample() <= input_args["de_ratio"])
    
    if do_differential_evolution:
        print(f'Starting differential_evolution for pid {os.getpid()} - {exp_to_optimize} - {obs_to_optimize} - time value: {t_to_optimize}')
        
        # Differential evolution allows us to establish our own initial population
        init = create_init_pop(theta0_log, bounds, input_args["pop_size"])
        with silent_errors(sys.stderr, os.devnull):
            res = differential_evolution(
                func=f_cost_PPL_log, args=args, bounds=bounds,
                x0=theta0_log, disp=print_iterations, 
                maxiter=input_args["max_iter"], callback=callback, init=init)
    else:
        print(f'Starting dual_annealing for pid {os.getpid()} - {exp_to_optimize} - {obs_to_optimize} - time value: {t_to_optimize}')
        n_iter = 1 # used for printing the current iteration in the dual_annealing callback
        bounds = bounds_to_tuples(bounds.lb, bounds.ub, len(bounds.lb))
        with silent_errors(sys.stderr, os.devnull):
            try:
                res = dual_annealing(
                    func=f_cost_PPL_log, args=args, bounds=bounds,
                    x0=theta0_log, maxiter=input_args["max_iter"], 
                    callback=callback_dual_annealing)
            except Exception as e:
                print(f"Error during dual_annealing: {e}")

    # reconstruct full parameter vector and find the optimized PPL value    
    p_full = reconstruct_parameter_vector(res['x'], theta0_constants_log, constant_indices)
    p = np.exp(p_full).round(ROUNDING_PRECISION)
    optimized_PPL_value, _ = f_cost_PPL(p, sims, data, model, exp_to_optimize, obs_to_optimize, t_to_optimize) 
    
    # Save the final results
    file_name = f"./results_PPL/{model.name}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}/optPPL({optimized_PPL_value:e}) - {datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    with open(file_name, "w") as file:
        out = {"f": optimized_PPL_value, "x": p}
        json.dump(out, file, cls=NumpyArrayEncoder)

    # Update the min/max status in the min_max.json file
    if direction == 1:
        min_max['minimized'] = True
    else:
        min_max['maximized'] = True
    
    with open(f"./results_PPL/{model.name}/{exp_to_optimize}_{obs_to_optimize}_{t_to_optimize}/minimized_maximized/min_max.json", 'w') as f:
        json.dump(min_max, f, cls=NumpyArrayEncoder)
    
    # Remove the temporary file created by the callback function
    try:
        os.remove(temp_filename)
    except FileNotFoundError:
        print(f"Could not remove temporary file '{temp_filename}'. It might have been removed already.")
