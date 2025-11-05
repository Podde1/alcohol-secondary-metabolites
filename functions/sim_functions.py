import glob
import json
import os
from json import JSONEncoder

import numpy as np
from functions.format_json import format_json_file
from scipy.integrate import trapezoid


class NumpyArrayEncoder(JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return JSONEncoder.default(self, obj)


# Define a function to get the combined PEth
def combine_PEth(low, high):
    return (np.array(low) * 16 + np.array(high) * 11) / (16 + 11)


# Define a function to calculate adhoc costs
def calculate_adhoc(sim):
    adhoc = 0
    
    # extract simulation times
    time_vector = sim.time_vector
    
    # check relative contribution of different EtOH eliminations
    ADH_effect    = round(trapezoid(sim.feature_values[:, sim.feature_names.index('r_ADH')]   , x=time_vector) , 5)
    CYP2E1_effect = round(trapezoid(sim.feature_values[:, sim.feature_names.index('r_CYP2E1')], x=time_vector) , 5)
    UAC_effect    = round(trapezoid(sim.feature_values[:, sim.feature_names.index('r_UAC')]   , x=time_vector) , 5)
    EtG_effect    = round(trapezoid(sim.feature_values[:, sim.feature_names.index('r_EtG')]   , x=time_vector) , 5)
    EtS_effect    = round(trapezoid(sim.feature_values[:, sim.feature_names.index('r_EtS')]   , x=time_vector) , 5)
    PEth_effect   = round(trapezoid(sim.feature_values[:, sim.feature_names.index('r_PEth')]  , x=time_vector) , 5)
    total_effect  = ADH_effect + CYP2E1_effect + UAC_effect + EtG_effect + EtS_effect + PEth_effect
    
    if ADH_effect < 0.9*total_effect: # less than 90%
        adhoc += 100 + 10*(0.9*total_effect - ADH_effect)
    
    if CYP2E1_effect < 0.001*total_effect: # less than 0.1%
        adhoc += 100 + 10*(0.001*total_effect - CYP2E1_effect)    
    
    if UAC_effect > 0.05*total_effect: # greater than 5%
        adhoc += 100 + 10*(UAC_effect - 0.05*total_effect)
        
    if EtG_effect > 0.015*total_effect: # greater than 1.5%
        adhoc += 100 + 100*(EtG_effect - 0.015*total_effect)
        
    if EtS_effect > 0.002*total_effect: # greater than 0.2%
        adhoc += 100 + 100*(EtS_effect - 0.002*total_effect)
        
    if PEth_effect > 0.001*total_effect: # greater than 0.1%
        adhoc += 100 + 100*(PEth_effect - 0.001*total_effect)
    
    return adhoc


# Define a function to get the initial conditions
def get_initial_conditions(model, p):
    p_names = model.parameter_names
    state_names = model.state_names

    ic = model.state_values.copy()
    ic[state_names.index("Vasopressin")] =  p[p_names.index("k_basal_vasopressin")]/ p[p_names.index("k_clearance_vasopressin")]
    
    PEth_bound_scale = p[p_names.index("k_PEth_bind")] / p[p_names.index("k_PEth_release")] + 1
    
    return ic, PEth_bound_scale


# Define cost function
def f_cost(p, sims, D, model, print_costs=False):
    ic_PEth_L, ic_PEth_H = p[-2], p[-1]
    p = p[0:-2]
    
    ic, PEth_bound_scale = get_initial_conditions(model, p)
    idx_PEth = model.state_names.index("PEth")
    idx_PEth_Bound = model.state_names.index("PEth_Bound")
        
    cost, adhoc = 0, 0
    for k_exp, d in D.items():
        if k_exp == "Javors_Combined":
            continue
        elif k_exp == "Javors_Low":
            ic[idx_PEth] = ic_PEth_L
            ic[idx_PEth_Bound] = ic_PEth_L*PEth_bound_scale
        elif k_exp == "Javors_High":
            ic[idx_PEth] = ic_PEth_H
            ic[idx_PEth_Bound] = ic_PEth_H*PEth_bound_scale
        else:
            ic[idx_PEth] = 0
            ic[idx_PEth_Bound] = 0
        
        try:
            sim = sims[k_exp]
            sim.simulate(parameter_values=p, state_values=ic, iterative=True)
            
            adhoc += calculate_adhoc(sim)
            for k_obs, obs in d["Observables"].items():
                idx = sim.feature_names.index(k_obs)
                y_sim = sim.feature_values[:, idx].copy()

                if any([e in k_exp for e in ["Javors", "Okabe"]]) and k_obs != "BrAC_g_dL": # If the experiment is either a Javors or an Okabe experiment, remove the basal value
                    if "Low" in k_exp and k_obs=="PEth":
                        PEth_L = y_sim.copy()
                    elif "High" in k_exp and k_obs=="PEth":
                        PEth_H = y_sim.copy()
                    
                    y_sim -= y_sim[0]

                y_sim = y_sim[np.searchsorted(sim.time_vector, obs["Time"])]
                cost += np.square((obs['Mean']-y_sim)/obs['SEM']).sum()

                if print_costs:
                    c = np.square((obs['Mean']-y_sim)/obs['SEM']).sum()
                    print(f"{k_exp}-{k_obs}: {c}")
        except Exception as e:
            if "CVODE" not in str(e):
                print(f"Error in {k_exp}: {e}")
            cost += 1e20

    # if the simulation has crashed, dont calculate the costs for the combined PEth
    if "Javors_Combined" in D.keys() and cost < 1e20:
        obs = D["Javors_Combined"]["Observables"]["PEth"]
        y_sim = combine_PEth(PEth_L, PEth_H)

        y = np.array(obs['Mean'])
        sem = np.array(obs['SEM'])

        cost += np.square((y-y_sim)/sem).sum()
        if print_costs:
            c = np.square((y-y_sim)/sem).sum()
            print(f"Javors_Combined-PEth: {c}")

    return cost + adhoc


# Define a function to collect PPL uncertainty
def collect_PPL_uncertainty(model, sims, data, individual=False):
    #%% create a dictionary to store results
    UC_data = {}
    all_observables = []
    
    # define the time step for the uncertainty calculation
    if not individual:
        t_idx_javors_short = [i for i in range(0, len(data["Javors_Low"]["all_times"])) if data["Javors_Low"]["all_times"][i] == 375]
        t_step = 1
        t_step_long = 60
    else:
        t_step = 5
    
    # create the UC_data structure
    for k_exp, d in data.items():
        UC_data[k_exp] = {}
        for k_obs, _ in d["Observables"].items():
            UC_data[k_exp][k_obs] = {}
            
            if any([e in k_exp for e in {"Javors_Low", "Javors_High"}]):
                t_UC = np.arange(0, d["all_times"][t_idx_javors_short]+t_step, t_step)
            # build custom time vector with lower resolution for the long term simulation if Javors Combined
            elif "Javors_Combined" in k_exp:
                t_UC = np.concatenate([
                    np.arange(0, data["Javors_Low"]["all_times"][t_idx_javors_short], t_step),
                    np.arange(
                        data["Javors_Low"]["all_times"][t_idx_javors_short]+1,
                        data["Javors_Combined"]["all_times"][-1],
                        t_step_long)
                    ])
            else:
                t_UC = np.arange(0, d["all_times"][-1]+t_step, t_step)
            
            UC_data[k_exp][k_obs]["Time"] = t_UC
            UC_data[k_exp][k_obs]["Max"] = [float('-inf')] * len(t_UC)
            UC_data[k_exp][k_obs]["Min"] = [float('inf')]  * len(t_UC)
    
            if k_obs not in all_observables and 'BrAC' not in k_obs:
                all_observables.append(k_obs)
            elif k_obs not in all_observables: # "BrAC_g_dL" is complicated to search for, add "BrAC" instead
                all_observables.append('BrAC')
    
    #%% loop over the PPL results folder and add the results to the UC structure
    root_directory = f"./results_PPL/{model.name}"
    subdirs = [d for d in os.listdir(root_directory) if os.path.isdir(os.path.join(root_directory, d))]
    
    # define indexes
    idx_PEth = model.state_names.index("PEth")
    idx_PEth_Bound = model.state_names.index("PEth_Bound")
    idx_yPEth = model.feature_names.index("PEth")

    # iterate over every subdirectory
    print("Starting to process subdirectories...")
    for i, subdir in enumerate(subdirs):
        if i%50 == 0:
            print(f"Processing subdirectory {100*(i/len(subdirs)):.2f} %")
        
        # iterate over every file
        files = glob.glob(os.path.join(root_directory, subdir, "*.json"))
        for file in files:
            if file.endswith(".json"):
                try:  
                    with open(f"{file}", 'r') as f:
                        res = json.load(f)
                    
                    ic_PEth_L, ic_PEth_H = float(res['x'][-2]), float(res['x'][-1])     
                    p = np.array(res['x'][:-2], dtype=float)
                    ic, PEth_bound_scale = get_initial_conditions(model, p)
                    
                    for k_exp, d in data.items():
                        if k_exp == "Javors_Low":
                            ic[idx_PEth] = ic_PEth_L
                            ic[idx_PEth_Bound] = ic_PEth_L*PEth_bound_scale
                        elif k_exp == "Javors_High":
                            ic[idx_PEth] = ic_PEth_H
                            ic[idx_PEth_Bound] = ic_PEth_H*PEth_bound_scale
                        else:
                            ic[idx_PEth] = 0
                            ic[idx_PEth_Bound] = 0

                        if k_exp != "Javors_Combined":
                            sim = sims[k_exp]
                            if "Javors" in k_exp:
                                t_high_res = np.arange(0, d["all_times"][t_idx_javors_short]+t_step, t_step)
                            else:
                                t_high_res = np.arange(0, d["all_times"][-1]+t_step, t_step)
                            sim.simulate(time_vector=t_high_res, parameter_values=p, state_values=ic)
                            
                            for k_obs in d["Observables"]:
                                idx_obs = sim.feature_names.index(k_obs)
                                y_sim = sim.feature_values[:, idx_obs]
                                
                                if any([e in k_exp for e in ["Javors", "Okabe"]]) and k_obs != "BrAC_g_dL": # If the experiment is either a Javors or an Okabe experiment, remove the basal value
                                    y_sim -= y_sim[0]

                                # save the uncertainty data    
                                UC_data[k_exp][k_obs]["Max"] = np.maximum(UC_data[k_exp][k_obs]["Max"], y_sim)
                                UC_data[k_exp][k_obs]["Min"] = np.minimum(UC_data[k_exp][k_obs]["Min"], y_sim)
                            
                        else:
                            t_high_res = np.concatenate([
                                np.arange(0, data["Javors_Low"]["all_times"][t_idx_javors_short], t_step),
                                np.arange(
                                    data["Javors_Low"]["all_times"][t_idx_javors_short]+1,
                                    data["Javors_Combined"]["all_times"][-1],
                                    t_step_long)
                                ])
                            
                            sim_low = sims["Javors_Low"]
                            ic[idx_PEth] = ic_PEth_L
                            ic[idx_PEth_Bound] = ic_PEth_L*PEth_bound_scale
                            sim_low.simulate(time_vector=t_high_res, parameter_values=p, state_values=ic, iterative=True)

                            sim_high = sims["Javors_High"]
                            ic[idx_PEth] = ic_PEth_H
                            ic[idx_PEth_Bound] = ic_PEth_H*PEth_bound_scale
                            sim_high.simulate(time_vector=t_high_res, parameter_values=p, state_values=ic, iterative=True)
                            
                            y_sim = combine_PEth(sim_low.feature_values[:, idx_yPEth], sim_high.feature_values[:, idx_yPEth])
                            
                            # save the uncertainty data    
                            UC_data[k_exp][k_obs]["Max"] = np.maximum(UC_data[k_exp][k_obs]["Max"], y_sim)
                            UC_data[k_exp][k_obs]["Min"] = np.minimum(UC_data[k_exp][k_obs]["Min"], y_sim)
            
                except json.JSONDecodeError:
                    print(f"Error decoding JSON from file: {file}")
            
    #%% save the uncertainty
    if not individual:
        file_name = f"results/{model.name}/UC/UC_PPL_{model.name}.json"
    else:
        file_name = f"results/{model.name}/UC/UC_PPL_{model.name}_individual.json"
    with open(file_name, 'w') as f:
        json.dump(UC_data, f, cls=NumpyArrayEncoder)
    
    # format the json file to a readable format
    format_json_file(file_name, file_name)
