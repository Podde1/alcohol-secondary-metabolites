import copy
import glob
import pandas as pd
import json
import os
from json import JSONEncoder

import numpy as np
import sund
from scipy.stats import chi2

from functions.format_json import format_json_file

# Custom JSON encoder to handle numpy arrays
class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)


# Function to load the best parameters from a folder
def load_best_parameters(folder, key=None, param_key='x', cost_key='f', print_names=False, model=None, direction=1):
    """Load the best parameters from a folder with json files. The best parameters are the ones with the lowest cost.
    The function assumes that the json files have the following structure:
    {
        "cost": [cost of the parameters]
        "x": [list of parameters],
    }

    Args:
        folder (string): The folder to search for the results json files.
        key (str, optional): A key that the files must contain to be considered. Defaults to None.
        param_key (str, optional): The key in the json file for parameter values. Defaults to 'x'.
        cost_key (str, optional): The key in the json file for the cost. Defaults to 'f'.

    Returns:
        list: The best parameter values.
    """

    if not os.path.exists(folder) or len(os.listdir(folder))==0:
        print(f"No best parameters found in {folder}.") 
        if model is None:
            return []
        if model is not None and "prediction" in model.name:
            print(f"Using default values from model {model.name}")
            return model.parameter_values
        else:
            print(f"Using default values from model {model.name} and PEth(0) = 1e-6.")
            return np.append(model.parameter_values, [1e-6, 1e-6])
        
    files = os.listdir(folder)
    
    if key is not None:
        files = [f for f in files if key in f] 

    results = []
    for file in files:
        if file.endswith(".json"):
            try:
                with open(f"{folder}/{file}", 'r') as f:
                    results.append(json.load(f))
            except json.JSONDecodeError:
                print(f"Could not load {folder}/{file}")
            except FileNotFoundError:
                print(f"The file '{folder}/{file}' does not exist. If it is a temporary file, it might have been removed and this error can be ignored.")
            except PermissionError:
                print(f"Permission denied for file '{folder}/{file}'. If it is a temporary file, it might have been removed and this error can be ignored.")
    
    if direction == 1:
        best_result = min(results, key=lambda x: x[cost_key])
    else:
        best_result = max(results, key=lambda x: x[cost_key])
    if print_names:
        print(best_result)
        
    return best_result[param_key]


# Function to load and process data from a JSON file
def load_and_process_data(file_path, printDOF=0):
    with open(file_path, 'r') as f:
        data = json.load(f)

    for k, d in data.items():
        d.pop("meta", None)
        times = [t for _, var in d["Observables"].items() for t in var["Time"]]+[0]

        if "Javors" in k:
            times += data["Javors_Combined"]["Observables"]["PEth"]["Time"]

        d["all_times"] = np.unique(np.array(times))
        for _, obs in d["Observables"].items():
            obs["Mean"] = np.array(obs["Mean"])
            obs["SEM"] = np.array(obs["SEM"])
    if printDOF:
        dof = get_dof(data)
        print(f'DOF = {dof}\nchi2-cutoff = {chi2.ppf(1-0.05, dof)}')
    
    return data


# Function to get the degrees of freedom from the data
def get_dof(data):
    dof = 0
    for _, d in data.items():
        for _, obs in d["Observables"].items():
            dof += len([elem for elem in obs["SEM"] if not float(elem) == float('inf')])
    
    return dof


# Function to create a simulation object from input data
def create_sim_from_input_dict(model, inputs, time_points, use_as_feature=True):
    act = sund.Activity(time_unit='m')
    for key, inp in inputs.items():
        if inp["type"] == "constant":
            act.add_output(name=key, type=inp["type"], f=inp["f"], feature=use_as_feature)
        else:
            act.add_output(name=key, type=inp["type"], t=np.array(inp["t"][1:]), f=np.array(inp["f"]), feature=use_as_feature)

    sim = sund.Simulation(models=model, activities=act, time_unit='m', time_vector=time_points)
    return sim


# Setup simulation object
def create_sims_from_data(model, data):
    sims = dict()
    for k, v in data.items():
        if k == "Javors_Combined":
            continue
        else:
            sims[k] = create_sim_from_input_dict(model, v["input"], v["all_times"])
    return sims


# Setup the optimizer folders
def setup_OPT(model, res_folder_name, data=[]):
    # initialize the folder if needed
    os.makedirs(f"{res_folder_name}", exist_ok=True)

    # Create subfolder for the model
    sub_folder_name = f"{res_folder_name}/{model.name}"
    os.makedirs(sub_folder_name, exist_ok=True)


# Setup the parameter identifiability folders
def setup_PI(model, res_folder_name, data=[]):
    # initialize the folder if needed
    os.makedirs(f"{res_folder_name}", exist_ok=True)
    
    # find subfolder names
    PI_foldername = f"{res_folder_name}/{model.name}"

    # Initialize the PI folder
    if not os.path.exists(PI_foldername) or len(os.listdir(PI_foldername)) == 0:
        os.makedirs(PI_foldername, exist_ok=True)

        # If the current model has not been tested, save an initial guess for all parameters
        theta_best = load_best_parameters(f"./results/{model.name}", cost_key='f', model=model)
        
        # save the initial guess for all parameters
        for p_idx, p_name in enumerate(model.parameter_names):
            try:
                filename = f"{PI_foldername}/{model.name}-{p_name}-initial-({theta_best[p_idx]:e}).json"
                with open(filename, 'w') as file:
                    out = {"f": theta_best[p_idx], "x": theta_best}
                    json.dump(out, file, cls=NumpyArrayEncoder)
            except PermissionError:
                print(f"Permission denied for file '{filename}'. Not saving current solution.")


# Setup the prediction profile likelihood folders
def setup_PPL(model, sims, data, chi2_limit, validation_experiments):
    # PPL objective function to find PPL value for the best parameters
    # cannot be imported due to circular dependencies
    from functions.sim_functions import combine_PEth, f_cost
    def f_cost_PPL(p, sims, D, model, exp_to_optimize, obs_to_optimize, t_to_optimize):    
    
        cost = f_cost(p, sims, D, model)
        try:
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
            print(f"Error in {exp_to_optimize}: {e}")
            PPL_value = 1e20
                    
        return PPL_value, cost
    # Initialize folder
    os.makedirs(f"./results_PPL/{model.name}", exist_ok=True)
    
    # do not calculate cost for validation experiments
    ALL_DATA_PPL = copy.deepcopy(data)
    for k_exp, d in ALL_DATA_PPL.items():
        if k_exp in validation_experiments:
            for k_obs in d["Observables"]:
                d["Observables"][k_obs]["SEM"] = [np.inf for _ in range(0, len(d["Observables"][k_obs]["SEM"]))]

    #%% find number of combinations to iterate over
    PPL_combinations = {}
    iter = 0
    for k_exp, d in data.items():
        # no reasons to look for the PPL value if no activity has started yet - i.e. we are in steady state
        t_first_activity = min((t for _, inp in d["input"].items() if "t" in inp and inp["type"] != "constant" for t in inp["t"] if t != float('-inf')))
        for k_obs, obs in d["Observables"].items():
            for t in obs["Time"]:
                if t > t_first_activity:
                    PPL_combinations[iter] = {"k_exp": k_exp, "k_obs": k_obs, "Time": t}
                    iter += 1

    # load best solution
    theta_best = load_best_parameters(f"./results/{model.name}", cost_key='f', model=model) # The best parameters found so far with respect to the agreement to data

    # iterate over all combinations of experiments, observables and time points
    for k_exp, d in data.items():
        for k_obs, obs in d["Observables"].items():
            for t in obs["Time"]:
                # Initialize subfolder
                if not os.path.exists(f"./results_PPL/{model.name}/{k_exp}_{k_obs}_{t}"):
                    os.makedirs(f"./results_PPL/{model.name}/{k_exp}_{k_obs}_{t}")
                
                    # find PPL cost and save the PPL objective value if the cost is lower than chi2-limit
                    PPL_obj, cost = f_cost_PPL(theta_best, sims, data, model, k_exp, k_obs, t)
                    if cost > chi2_limit:
                        print(f"cost > limit: not saving value for: {k_exp}-{k_obs}-time_value-{t}")
                    else:
                        try:
                            with open(f"./results_PPL/{model.name}/{k_exp}_{k_obs}_{t}/{k_exp}_{k_obs}_{t} initial({PPL_obj:e}).json", 'w') as file:
                                out = {"f": PPL_obj, "x": theta_best}
                                json.dump(out, file, cls=NumpyArrayEncoder)
                        except PermissionError:
                            print(f"Permission denied for file './results_PPL/{model.name}/{k_exp}_{k_obs}_{t}/{k_exp}_{k_obs}_{t}.json'. Not saving current solution.")

                    # also save a file to keep track of if the time point has been minimized/maximized already
                    bool_dict = {"minimized": False, "maximized": False}
                    os.makedirs(f"./results_PPL/{model.name}/{k_exp}_{k_obs}_{t}/minimized_maximized", exist_ok=True)
                    with open(f"./results_PPL/{model.name}/{k_exp}_{k_obs}_{t}/minimized_maximized/min_max.json", 'w') as file:
                        json.dump(bool_dict, file, cls=NumpyArrayEncoder)
                
                else:
                    # load file that checks progress
                    with open(f"./results_PPL/{model.name}/{k_exp}_{k_obs}_{t}/minimized_maximized/min_max.json") as ff:
                        min_max = json.load(ff)
                    
                    # check if PPL value has already been estimated - if yes pop the index
                    if min_max["minimized"] == True and min_max["maximized"] == True:
                        idx_to_pop = [i for i in PPL_combinations.keys() if PPL_combinations[i]['k_exp']==k_exp and PPL_combinations[i]['k_obs']==k_obs and PPL_combinations[i]['Time']==t]
                        PPL_combinations.pop(idx_to_pop[0])
    
    return ALL_DATA_PPL, PPL_combinations


# Function to extract max and min parameter values from results_PI
def extract_max_min_param_values(model):
    # Get all JSON files from the results_PI directory
    json_files = glob.glob(os.path.join(f"results_PI/{model.name}/", "*.json"))
    
    if not json_files:
        print(f"No JSON files found in results_PI/{model.name}/")
        return
    
    # Prepare column names
    column_names = ['cost'] + model.parameter_names.copy() + ['ic_PEth_L', 'ic_PEth_H']
    
    # Initialize lists to store parameter values
    all_data = []
    
    # Iterate over JSON files and extract parameter values
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
                
            # Extract cost and parameters
            cost = data.get('f', np.nan)
            params = data.get('x', [])
            
            # Create a row with cost + parameters
            if params:
                row = [cost] + params
                all_data.append(row)
                
        except (json.JSONDecodeError, FileNotFoundError, PermissionError) as e:
            print(f"Could not load {json_file}: {e}")
    
    if not all_data:
        print("No valid data found in JSON files")
        return
    
    # Create DataFrame from all data
    df = pd.DataFrame(all_data, columns=column_names)
    
    # Create dictionary structure with max/min values for each parameter
    param_extremes = {}
    
    for col in column_names:
        min_val = df[col].min()
        max_val = df[col].max()
        
        # Find the rows that contain the min and max values
        min_row_idx = df[col].idxmin()
        max_row_idx = df[col].idxmax()
        
        min_row_values = df.loc[min_row_idx].values.tolist()
        max_row_values = df.loc[max_row_idx].values.tolist()
        
        # Store min and max values with their complete parameter vectors
        param_extremes[col] = {
            'min': {
                'value': min_val,
                'params': min_row_values
            },
            'max': {
                'value': max_val,
                'params': max_row_values
            }
        }
    
    # Ensure the UC directory exists
    os.makedirs(f"results_PI/{model.name}/UC", exist_ok=True)
    
    # Save the results to a JSON file
    file_name = f"results_PI/{model.name}/UC/max_min_parameter_values.json"
    with open(file_name, 'w') as f:
        json.dump(param_extremes, f, cls=NumpyArrayEncoder, indent=4)
    
    # format the JSON file for better readability
    format_json_file(file_name, file_name)