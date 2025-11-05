import copy
import json
import os

from matplotlib import rcParams
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

from functions.sim_functions import combine_PEth, get_initial_conditions
from functions.utils import create_sim_from_input_dict

FIG_WIDTH_A4_CM  = 19.0
FIG_HEIGHT_A4_CM = (19/21)*29.7
FIG_WIDTH_SQUARE_CM  = 19.0
FIG_HEIGHT_SQUARE_CM = 19.0
LINE_WIDTH = 2
FONT_SIZE_TITLE = 10
FONT_SIZE_AXIS = 8
FONT_SIZE_LEGEND = 8
FONT_SIZE_ANNOTATION = 12

INPUT_RECTANGLE_HIGHT = 0.03

rcParams['font.family'] = 'sans-serif'

ANNOTATIONS = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']

# Convert RGB 255 to float
def rgb_255_to_float(rgb):
    if rgb != 'None':
        return (rgb[0]/255.0, rgb[1]/255.0, rgb[2]/255.0)
    else:
        return 'None'


# function to create and build the figure object by adding the axes defined in data file
def create_and_load_axis_object(figs, fig_num, plot_info, fig_width=FIG_WIDTH_A4_CM, fig_height=FIG_HEIGHT_A4_CM):
    # if the figure is provided - create the figure and add the figure object to the figure dictionary 
    if fig_num not in figs:
        figs[fig_num] = {"fig": plt.figure(
            figsize=(fig_width*(1/2.54), fig_height*(1/2.54))), "axs": {}}
    
    # if the axis object, i.e. subplot, is not created - create it and add it to the figure dictionary
    if plot_info["subplot_idx"] not in figs[fig_num]["axs"]:
        m, n = plot_info["shape"]
        figs[fig_num]["axs"][plot_info["subplot_idx"]] = figs[fig_num]["fig"].add_subplot(m, n, plot_info["subplot_idx"])
    
    # return the current axis object
    return figs[fig_num]["axs"][plot_info["subplot_idx"]]

# function to set the annotation on the axis object
def set_annotation(ax, annotation_id, x=0.02, y=1.02, fs=FONT_SIZE_ANNOTATION):
    ax.text(x, y, ANNOTATIONS[annotation_id], fontsize=fs, 
            fontweight='bold', transform=ax.transAxes, va='top', ha='left')


# function to set the axis information, i.e. title, labels, limits, etc.
def set_axis_information(ax, plot_info, xlim=[]):
    if "title" in plot_info:
        ax.set_title(plot_info["title"], fontsize=FONT_SIZE_TITLE)
    if "xlabel" in plot_info:
        ax.set_xlabel(plot_info["xlabel"], fontsize=FONT_SIZE_AXIS)
    if "ylabel" in plot_info:
        ax.set_ylabel(plot_info["ylabel"], fontsize=FONT_SIZE_AXIS)
    if "ylim" in plot_info:
        ax.set_ylim(plot_info["ylim"])
    else:
        highest_y = ax.get_ylim()[1]
        decimal = int(np.floor(np.log10(highest_y)))
        precision = 10**(decimal - 1)
        ymax = np.ceil(highest_y / precision) * precision
        ax.set_ylim([0, ymax])
    
    if len(xlim)>0:
        ax.set_xlim(xlim)
    elif "xlim" in plot_info and len(plot_info["xlim"])>0:
        ax.set_xlim(plot_info["xlim"])
    
    ax.tick_params(axis='both', which='major', labelsize=FONT_SIZE_AXIS)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    set_num_yticks(ax, plot_info)
    set_num_xticks(ax, plot_info)


# function to set the precision of the axis ticks based on the values
def custom_axis_precision(ax, values, axis='y'):
    precision_0_decimal_place = [bool(val == int(val)) for val in values] # check if there are any value with more than 0 decimal places
    precision_1_decimal_place = [bool(round(val, 2) == round(val, 1)) for val in values] # check if there are any value with more than 1 decimal places
    precision_2_decimal_place = [bool(round(val, 3) == round(val, 2)) for val in values] # check if there are any value with more than 2 decimal places
    
    if axis == 'y':
        if sum(precision_0_decimal_place) == len(values):
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        elif sum(precision_1_decimal_place) == len(values):
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        elif sum(precision_2_decimal_place) == len(values):
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        else:
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
    else:    
        if sum(precision_0_decimal_place) == len(values):
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
        elif sum(precision_1_decimal_place) == len(values):
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
        elif sum(precision_2_decimal_place) == len(values):
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        else:
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))


# function to return the closest dividable number based on the step size
def return_closest_dividable_number(max, min, num_values=5):
    # step size
    number_of_steps = num_values - 1
    step = (max-min) / number_of_steps
    
    if step < 1:
        precision_value_number = 5
        corrector_value_numbers = 10**(abs(np.floor(np.log10(step)))+1)
    elif step < 10:
        precision_value_number = 10
        corrector_value_numbers = 10**(1 - np.floor(np.log10(step)))
    else:
        precision_value_number = 10
        corrector_value_numbers = 10**(2 - np.floor(np.log10(step)))
    
    # round up the step value using ceil function and the chosen precision value - the the step is < 1 use the corrector value to assign it correctly
    rounded_step = np.ceil(step*corrector_value_numbers / precision_value_number) * precision_value_number / corrector_value_numbers
    
    # return the ymax value
    return min + rounded_step * number_of_steps


# function to set the number of y-ticks based on the dictionary provided
def set_num_yticks(ax, d):
    if "num_yticks" in d:
        num = d["num_yticks"]
    else:
        num = 5
    ymin, ymax = ax.get_ylim()
    ymax_updated = return_closest_dividable_number(ymax, ymin, num)
    
    # set axis ticks
    y_ticks = np.linspace(ymin, ymax_updated, num)
    ax.set_yticks(y_ticks)
    custom_axis_precision(ax, y_ticks, axis='y')


# function to set the number of x-ticks based on the dictionary provided
def set_num_xticks(ax, d):
    if "num_xticks" in d:
        num = d["num_xticks"]
    else:
        num = 4
    xmin, xmax = ax.get_xlim()
    xmax_updated = return_closest_dividable_number(xmax, xmin, num)
    
    # set axis ticks
    x_ticks = np.linspace(xmin, xmax_updated, num)
    ax.set_xticks(x_ticks)
    custom_axis_precision(ax, x_ticks, axis='x')


# function to add drinking patches to the axis object
def add_drinking_patches(ax, input_dict):
    y0 = ax.get_ylim()[0]
    y1 = (ax.get_ylim()[1]-ax.get_ylim()[0])*INPUT_RECTANGLE_HIGHT
    for t_id in range(1, len(input_dict["input"]["vol_drink_per_time"]["t"]), 2):
        x0 = input_dict["input"]["vol_drink_per_time"]["t"][t_id]
        x1 = input_dict["input"]["vol_drink_per_time"]["t"][t_id+1] - input_dict["input"]["vol_drink_per_time"]["t"][t_id]
        ax.add_patch(Rectangle((x0, y0), x1, y1, color='k'))


# function to create an empty axis object
def empty_axis(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)

    # Remove ticks
    ax.tick_params(left=False, bottom=False)  # Remove tick marks on axes
    ax.set_xticks([])  # Remove x-axis tick labels
    ax.set_yticks([])  # Remove y-axis tick labels
    
    # remove the background
    ax.set_facecolor("none")


# function to create an empty axis object with a legend
def create_legend_empty_axis(ax, sim_labels=['default'], c_lines=[[0, 0, 0]], c_errors=[[0, 0, 0]], c_individuals=[[0, 0, 0]], uncertainties=False, show_drink_patch=False):
    empty_axis(ax)
    
    for c_line, sim_label in zip(c_lines, sim_labels):
        if c_line != []:
            ax.plot([], [], color=rgb_255_to_float(c_line), linestyle=None, label=sim_label)
            if uncertainties:
                ax.fill_between([], [], [], color=rgb_255_to_float(c_line), alpha=0.3, label="Simulation uncertainty")
    for c_err in c_errors:
        if c_err != []:
            ax.errorbar(
                [], [], yerr=[], linestyle='', marker='o', markersize=4, capsize=6, 
                color=rgb_255_to_float(c_err), label="Data from study cohort")
    for c_marker in c_individuals:
        if c_marker != []:
            ax.plot(
                [], [], marker="x", markersize=4, linestyle='none', color=rgb_255_to_float(c_marker), 
                label="Individual data points")
    
    if show_drink_patch:
        ax.fill_between([], [], [], color=[0, 0, 0], label="Drink duration")


# function to get a color from a gradient based on an index
def get_color_from_gradient(start_rgb, end_rgb, num_steps, id_sample):
    """
    Generates a single color from a gradient based on an index.

    Args:
        start_rgb (tuple): Starting RGB color as (R, G, B) with values in [0, 255].
        end_rgb (tuple): Ending RGB color as (R, G, B) with values in [0, 255].
        num_steps (int): Total number of steps in the gradient.
        id_sample (int): The index of the step to get the color for.

    Returns:
        tuple: The RGB color in [0, 1] format for matplotlib.
    """
    start_rgb = np.array(start_rgb) / 255.0  # Normalize to [0, 1]
    end_rgb = np.array(end_rgb) / 255.0      # Normalize to [0, 1]
    
    # Interpolate the color based on id_sample
    color = start_rgb + (end_rgb - start_rgb) * id_sample / num_steps
    return tuple(color)


# function to plot the figures for the manuscript
def plot_manus_figures(parameter_values, sims, D, model, fig_names):
    ic_PEth_L, ic_PEth_H = parameter_values[-2], parameter_values[-1]
    p = parameter_values[0:-2]
    
    ic, PEth_bound_scale = get_initial_conditions(model, p)
    idx_PEth = model.state_names.index("PEth")
    idx_PEth_Bound = model.state_names.index("PEth_Bound")
    
    UC_data = {}
    if os.path.exists(f"results/{model.name}/UC/UC_PPL_{model.name}.json"):
        with open(f"results/{model.name}/UC/UC_PPL_{model.name}.json", 'r') as file:
            UC_data = json.load(file)

    d_javors = D.pop("Javors_Combined", None)
    
    figs = {}
    for k_exp, d in D.items():
        c_plot, c_eb, c_fill = 'blue', 'orange', 'orange'

        # Special cases for Javors PEth
        if k_exp == "Javors_Low":
            ic[idx_PEth] = ic_PEth_L
            ic[idx_PEth_Bound] = ic_PEth_L*PEth_bound_scale
        elif k_exp == "Javors_High":
            ic[idx_PEth] = ic_PEth_H
            ic[idx_PEth_Bound] = ic_PEth_H*PEth_bound_scale
        else:
            ic[idx_PEth] = 0
            ic[idx_PEth_Bound] = 0
        
        t_high_res = np.linspace(0, d["all_times"][-1], 5000)

        sim = sims[k_exp]
        sim.simulate(time_vector=t_high_res, parameter_values=p, state_values=ic)
        
        for k_obs, obs in d["Observables"].items():                
            plot_info = obs["plotting_info"]
            fig_num = plot_info["fig"]
            
            if fig_num in fig_names:
                if "plot_colors" in plot_info:
                    c_plot, c_eb, c_fill = rgb_255_to_float(plot_info["plot_colors"][0]), rgb_255_to_float(plot_info["plot_colors"][1]), rgb_255_to_float(plot_info["plot_colors"][2])
                
                idx = sim.feature_names.index(k_obs)
                y_sim = sim.feature_values[:, idx]
                if any([e in k_exp for e in ["Javors", "Okabe"]]) and k_obs != "BrAC_g_dL":
                    y_sim -= y_sim[0]
                
                ax = create_and_load_axis_object(
                    figs, fig_num, plot_info, 
                    fig_width=FIG_WIDTH_A4_CM, fig_height=FIG_HEIGHT_A4_CM)
                
                if "Points" in obs:
                    for _, ys in enumerate(obs["Points"]):
                        ax.plot(obs["Time"], ys, marker="x", markersize=4, linestyle='none', color=[0.7, 0.7, 0.7], lw=LINE_WIDTH)
                
                if UC_data:
                    ax.fill_between(
                        UC_data[k_exp][k_obs]["Time"], 
                        UC_data[k_exp][k_obs]["Min"], 
                        UC_data[k_exp][k_obs]["Max"], 
                        alpha=0.3, color=c_plot)
                ax.plot(sim.time_vector, y_sim, color=c_plot, label=plot_info["label"], lw=LINE_WIDTH)
                ax.errorbar(
                    obs['Time'], obs['Mean'], obs['SEM'], marker=plot_info["marker"], linestyle='',
                    markersize=4, capsize=4, color=c_eb, markerfacecolor=c_fill, markeredgecolor=c_eb)
                
                set_axis_information(ax, plot_info)
                add_drinking_patches(ax, d)
                
                # adjust font sizes for fig 2 and 3
                if fig_num == 2 or fig_num == 3:
                    ax.set_ylabel(plot_info["ylabel"], fontsize=FONT_SIZE_AXIS+4)
                    ax.set_title(plot_info["title"], fontsize=FONT_SIZE_AXIS+4)
                
                # if there are labels in the legend - add the legend
                if len(ax.get_legend_handles_labels()[1]) > 0:
                    ax.legend(facecolor='none', edgecolor='none', fontsize=FONT_SIZE_LEGEND)

    if d_javors is not None:
        plot_javors_combined(
            d_javors, D, sims, parameter_values, ic, 
            UC_data, figs, fig_names, c_plot, c_eb, c_fill)

    # Define a mapping for figure settings
    legend_settings = {
        2:  {"subplot": (6, 4, 12), "sim_labels": ["Low dose simulation", "Med dose simulation", "High dose simulation"], "c_lines": [[0, 0, 255], [127, 0, 127], [255, 0, 0]], "c_errors": [[0, 0, 0]], "c_individuals": [[180, 180, 180]]},
        3:  {"subplot": (6, 3, 9),  "sim_labels": ["Low dose simulation", "Med dose simulation", "High dose simulation"], "c_lines": [[0, 0, 255], [127, 0, 127], [255, 0, 0]], "c_errors": [[0, 0, 0]], "c_individuals": [[180, 180, 180]]},
        4:  {"subplot": (4, 3, 3),  "sim_labels": ["Best simulation"], "c_lines": [[27, 121, 57]],  "c_errors": [[128, 128, 128]], "c_individuals": []},
        11: {"subplot": (4, 3, 4),  "sim_labels": ["Best simulation"], "c_lines": [[30, 144, 255]], "c_errors": [[0, 0, 0]], "c_individuals": [[180, 180, 180]]},
        12: {"subplot": (4, 3, 6),  "sim_labels": ["Best simulation"], "c_lines": [[30, 144, 255]], "c_errors": [[0, 0, 0]], "c_individuals": []},
        13: {"subplot": (2, 3, 6),  "sim_labels": ["Best simulation"], "c_lines": [[30, 144, 255]], "c_errors": [[0, 0, 0]], "c_individuals": []},
    }
    
    for fig_num, figure in figs.items():
        # exclude the validation plots as the sensitivity analysis is done in another function and thus adding more axis objects
        if fig_num != 4:
            for annotation_counter, pos in enumerate(sorted(figure["axs"].keys())):
                set_annotation(figure["axs"][pos], annotation_counter)

        if fig_num in legend_settings:
            settings = legend_settings[fig_num]
            m, n, idx = settings["subplot"]
            figure["axs"][idx] = figure["fig"].add_subplot(m, n, idx)
            ax = figure["axs"][idx]
            create_legend_empty_axis(
                ax,
                sim_labels=settings["sim_labels"],
                c_lines=settings["c_lines"],
                c_errors=settings["c_errors"],
                c_individuals=settings["c_individuals"],
                uncertainties=True,
                show_drink_patch=True
            )
        
        # add the legend
        ax.legend(facecolor='none', edgecolor='none', fontsize=FONT_SIZE_LEGEND)
        
        fig = figure["fig"]
        fig.tight_layout()
        if fig_num in fig_names:
            fig.savefig(f"./figures/{fig_names[fig_num]}.png", dpi=300)
            fig.savefig(f"./figures/{fig_names[fig_num]}.svg")
        else:
            print(f"Not saving figure as figure number {fig_num} was not provided in input 'fig_names'")
    
    output = {}
    for fig_num, figure in figs.items():
        if "Figure 4" in fig_names[fig_num]:
            output[fig_num] = {"fig": figure["fig"], "axs": figure["axs"]}
    
    return output


# function to plot Javors combined results
def plot_javors_combined(d_javors, D, sims, p, ic, UC_data, figs, fig_names, c_plot, c_eb, c_fill):
    ic_PEth_L, ic_PEth_H = p[-2], p[-1]
    p = p[0:-2]
    
    obs = d_javors["Observables"]["PEth"]
    plot_info_javors = obs["plotting_info"]
    fig_num = plot_info_javors["fig"]
    
    sim_low = sims["Javors_Low"]
    sim_high = sims["Javors_High"]
    
    idx_PEth = sim_low.state_names.index("PEth")
    idx_PEth_Bound = sim_low.state_names.index("PEth_Bound")
    idx_yPEth = sim_low.feature_names.index("PEth")
    PEth_bound_scale = p[sim_low.parameter_names.index("k_PEth_bind")] / p[sim_low.parameter_names.index("k_PEth_release")] + 1
    
    if fig_num in fig_names:
        t_short_term = max(D["Javors_Low"]["Observables"]["PEth"]["Time"])
        t1 = np.linspace(0, t_short_term, 5000)
        t2 = np.linspace(t_short_term, max(obs["Time"]), 5000)

        # Javors low
        ic[idx_PEth] = ic_PEth_L
        ic[idx_PEth_Bound] = ic_PEth_L*PEth_bound_scale
        sim_low.simulate(time_vector=t1, parameter_values=p, state_values=ic, iterative=True)
        sim_low_short = copy.copy(sim_low)
        sim_low.simulate(time_vector=t2, parameter_values=p, iterative=True, reset=False)

        # Javors high
        ic[idx_PEth] = ic_PEth_H
        ic[idx_PEth_Bound] = ic_PEth_H*PEth_bound_scale
        sim_high.simulate(time_vector=t1, parameter_values=p, state_values=ic, iterative=True)
        sim_high_short = copy.copy(sim_high)
        sim_high.simulate(time_vector=t2, parameter_values=p, iterative=True, reset=False)
        
        # combined y_sim
        y_sim_short = combine_PEth(sim_low_short.feature_values[:, idx_yPEth], sim_high_short.feature_values[:, idx_yPEth])
        y_sim_long  = combine_PEth(sim_low.feature_values[:, idx_yPEth], sim_high.feature_values[:, idx_yPEth])
        
        if "plot_colors" in plot_info_javors:
            c_plot, c_eb, c_fill = rgb_255_to_float(plot_info_javors["plot_colors"][0]), rgb_255_to_float(plot_info_javors["plot_colors"][1]), rgb_255_to_float(plot_info_javors["plot_colors"][2])
        
        positions = [plot_info_javors["subplot_idx"], plot_info_javors["subplot_idx"]+1]
        times = [t1, t2/(60*24)]
        ySims = [y_sim_short, y_sim_long]
        UC_idxs = [[], []]
        if UC_data:
            UC_idxs = [
                [idx for idx, x in enumerate(UC_data["Javors_Combined"]["PEth"]["Time"]) if x<=t_short_term], 
                [idx for idx, x in enumerate(UC_data["Javors_Combined"]["PEth"]["Time"]) if x>t_short_term]
                ]
            
        for idx, _ in enumerate(positions):
            pos = positions[idx]
            time = times[idx]
            ySim = ySims[idx]
            UC_idx = UC_idxs[idx]
            
            plot_info_javors['subplot_idx'] = pos
            ax = create_and_load_axis_object(figs, fig_num, plot_info_javors, fig_width=FIG_WIDTH_SQUARE_CM, fig_height=FIG_HEIGHT_SQUARE_CM)

            t_scale = [60*24 if idx==1 else 1]
            if UC_data:
                ax.fill_between(
                    np.array(UC_data["Javors_Combined"]["PEth"]["Time"])[UC_idx]/t_scale, 
                    np.array(UC_data["Javors_Combined"]["PEth"]["Min"])[UC_idx], 
                    np.array(UC_data["Javors_Combined"]["PEth"]["Max"])[UC_idx], 
                    alpha=0.3, color=c_plot) 
            
            ax.plot(time, ySim, color=c_plot, label=plot_info_javors["label"], lw=LINE_WIDTH)
            
            idx_errobar = [i for i, x in enumerate(obs['Time']) if x in time*t_scale]
            ax.errorbar(
                np.array(obs['Time'])[idx_errobar], np.array(obs['Mean'])[idx_errobar], np.array(obs['SEM'])[idx_errobar], 
                marker=plot_info_javors["marker"], markersize=4, capsize=4, linestyle='', color=c_eb, markerfacecolor=c_fill, markeredgecolor=c_eb)

            if "Points" in obs:
                for _, ys in enumerate(obs["Points"]):
                    ax.plot(obs["Time"], ys, marker="x", markersize=4, linestyle='none', color=[0.7, 0.7, 0.7], lw=LINE_WIDTH)
            
            set_axis_information(ax, plot_info_javors, plot_info_javors["xlim"][idx])
            if "xlabel" in plot_info_javors and idx==1:
                ax.set_xlabel("Time (days)", fontsize=FONT_SIZE_AXIS)
            
            if idx==0:
                add_drinking_patches(ax, d_javors)
            
            if len(ax.get_legend_handles_labels()[1]) > 0:
                ax.legend(facecolor='none', edgecolor='none', fontsize=FONT_SIZE_LEGEND)


# function to plot sensitivity analysis
def plot_sensitivity(p, D, model, fig_names, figs={}):
    p = p[0:-2]
    sim_results = {}
    
    # options for sensitivity
    sexes = [0, 1]
    ages = [20, 40, 60, 70, 80]
    heights = [[1.5, 1.6, 1.7, 1.8], [1.60, 1.75, 1.85, 1.95]]
    bmis = [18, 20, 22, 24, 26, 28, 30, 32]

    num_combinations = len(sexes)*len(ages)*len(heights[0])*len(bmis)
    
    # set up
    for k_exp, d in D.items():
        sim_results[k_exp] = {"EtOH": [], "UAC": [], "EtG": [], "EtS": [], "TBW": []}
        
        for k_obs, obs in d["Observables"].items():                
            sim_results[k_exp][k_obs] = []

            # prepare figures
            plot_info = obs["plotting_info"]
            fig_num = plot_info["fig"]
            
            plot_info["subplot_idx"]+=1
            ax = create_and_load_axis_object(figs, fig_num, plot_info, fig_width=FIG_WIDTH_SQUARE_CM, fig_height=FIG_HEIGHT_SQUARE_CM)
    
    # simulate with different inputs
    for k_exp, d in D.items():
        t_high_res = np.arange(0, d["all_times"][-1], 0.1)
        
        for sex in sexes:
            d["input"]["sex"]["f"] = sex
            for age in ages:
                d["input"]["age"]["f"] = age
                for height in heights[sex]:
                    d["input"]["height"]["f"] = height
                    for bmi in bmis:
                        weight = bmi*height**2
                        d["input"]["weight"]["f"] = weight
                        
                        TBW = ( (1-sex)*((-2.097+0.1069*(height*100)+0.2466*weight)/(0.84*weight)) + sex*((2.447-0.09516*age+0.1074*(height*100)+0.3362*weight)/(0.84*weight)) )*weight
                        sim_results[k_exp]["TBW"].append(TBW)
                        
                        # create simulation object and simulate
                        sim = create_sim_from_input_dict(model, d["input"], d["all_times"], use_as_feature=False)
                        sim.simulate(time_vector=t_high_res, parameter_values=p)
                        
                        # store the results from every observable
                        for k_obs, obs in d["Observables"].items():                
                            sim_results[k_exp][k_obs].append((sim.feature_values[:, sim.feature_names.index(k_obs)]).tolist())
        
        # sort the results based on TBW to get a nice gradient
        sorted_indexes = [index for index, _ in sorted(enumerate(sim_results[k_exp]["TBW"]), key=lambda x: x[1])]
        
        gradient_colors = [
            [142, 196, 222],
            [2, 81, 150]
        ]
        # do the plotting
        for k_obs, obs in d["Observables"].items():                
            plot_info = obs["plotting_info"]
            fig_num = plot_info["fig"]
            ax = figs[fig_num]["axs"][plot_info["subplot_idx"]]
            
            # plot the simulations
            counter = 0
            for i in sorted_indexes:
                res = sim_results[k_exp][k_obs][i]
                counter += 1
                c_plot = rgb_255_to_float([
                    gradient_colors[0][0] - (gradient_colors[0][0] - gradient_colors[1][0]) * counter / num_combinations,
                    gradient_colors[0][1] - (gradient_colors[0][1] - gradient_colors[1][1]) * counter / num_combinations,
                    gradient_colors[0][2] - (gradient_colors[0][2] - gradient_colors[1][2]) * counter / num_combinations
                    ])
                ax.plot(t_high_res, res, color=c_plot, lw=LINE_WIDTH)
            
            # format subplots
            set_axis_information(ax, plot_info)
            add_drinking_patches(ax, d)
            
            # Create a color bar as right hand side y-axis
            colors = [
                rgb_255_to_float(gradient_colors[0]),
                rgb_255_to_float(gradient_colors[1])
            ]
            c_map = mcolors.LinearSegmentedColormap.from_list("custom_c_map", colors) # colors between rgb code when counter=0 and counter=255
            norm = mcolors.Normalize(vmin=min(sim_results[k_exp]["TBW"]), vmax=max(sim_results[k_exp]["TBW"])) # the colors correspond to the range [min(TBW),  max(TBW)]
            sm = plt.cm.ScalarMappable(cmap=c_map, norm=norm)
            sm.set_array([])
            c_bar = plt.colorbar(sm, ax=ax)
            c_bar.set_label('TBW (L)', fontsize=FONT_SIZE_AXIS)
            
            if len(ax.get_legend_handles_labels()[1]) > 0:
                ax.legend(loc="upper right", fontsize=FONT_SIZE_LEGEND, facecolor='none', edgecolor='none')

    for fig_num in figs:
        fig = figs[fig_num]["fig"]
        fig.tight_layout()
        
        # no annotation for the legend axis
        del figs[fig_num]["axs"][3]
        
        for annotation_counter, pos in enumerate(sorted(figs[fig_num]["axs"].keys())):
            set_annotation(figs[fig_num]["axs"][pos], annotation_counter)
        
        if fig_num in fig_names:
            fig.savefig(f"./figures/{fig_names[fig_num]}.png", dpi=300)
            fig.savefig(f"./figures/{fig_names[fig_num]}.svg")
        else:
            print(f"Not saving figure as figure number {fig_num} was not provided in input 'fig_names'")


# function to plot the DT prediction
def plot_DT_prediction(parameter_values, sims, D, model, fig_names):
    p = parameter_values[0:-2]
    
    ic, _ = get_initial_conditions(model, p)
    
    UC_data = {}
    if os.path.exists(f"results/{model.name}/UC/UC_PPL_{model.name}_individual.json"):
        with open(f"results/{model.name}/UC/UC_PPL_{model.name}_individual.json", 'r') as file:
            UC_data = json.load(file)
    
    figs = {}
    for k_exp, d in D.items():
        c_plot, c_eb, c_fill = 'blue', 'orange', 'orange'
        
        t_high_res = np.linspace(0, d["all_times"][-1], 5000)

        sim = sims[k_exp]
        sim.simulate(time_vector=t_high_res, parameter_values=p, state_values=ic)
        
        for k_obs, obs in d["Observables"].items():                
            plot_info = obs["plotting_info"]
            fig_num = plot_info["fig"]
            
            if fig_num in fig_names:
                if "plot_colors" in plot_info:
                    c_plot, c_eb, c_fill = rgb_255_to_float(plot_info["plot_colors"][0]), rgb_255_to_float(plot_info["plot_colors"][1]), rgb_255_to_float(plot_info["plot_colors"][2])
                
                idx = sim.feature_names.index(k_obs)
                y_sim = sim.feature_values[:, idx]
                
                ax = create_and_load_axis_object(
                    figs, fig_num, plot_info, 
                    fig_width=FIG_WIDTH_A4_CM, fig_height=FIG_HEIGHT_A4_CM)
                
                if UC_data:
                    ax.fill_between(
                        UC_data[k_exp][k_obs]["Time"], 
                        UC_data[k_exp][k_obs]["Min"], 
                        UC_data[k_exp][k_obs]["Max"], 
                        alpha=0.3, color=c_plot)
                
                ax.plot(sim.time_vector, y_sim, color=c_plot, label=plot_info["label"], lw=LINE_WIDTH)
                if "vodka" not in k_exp:
                    ax.errorbar(
                        obs['Time'], obs['Mean'], obs['SEM'], marker=plot_info["marker"], linestyle='',
                        markersize=4, capsize=4, color=c_eb, markerfacecolor=c_fill, markeredgecolor=c_eb)
                else:
                    k_exp_true = k_exp.strip(" - vodka")
                    ax.fill_between(
                        UC_data[k_exp_true][k_obs]["Time"], 
                        UC_data[k_exp_true][k_obs]["Min"], 
                        UC_data[k_exp_true][k_obs]["Max"], 
                        alpha=0.3, color=rgb_255_to_float(
                            D[k_exp_true]["Observables"][k_obs]["plotting_info"]["plot_colors"][0])
                    )
                set_axis_information(ax, plot_info)
                add_drinking_patches(ax, d)
                
                if UC_data:
                    # --- Find and mark non-overlapping predicted behavior ---
                    if plot_info["subplot_idx"] > 8:
                        end_last_drink = D[k_exp_true]["input"]["vol_drink_per_time"]["t"][-1]
                        UC_times  = np.array(UC_data[k_exp][k_obs]["Time"])
                        UC_min    = np.array(UC_data[k_exp][k_obs]["Min"])
                        UC_max    = np.array(UC_data[k_exp][k_obs]["Max"])

                        # Only consider uc points after last drink
                        mask_post_drink = UC_times > end_last_drink
                        times_post = UC_times[mask_post_drink]
                        min_post = UC_min[mask_post_drink]
                        max_post = UC_max[mask_post_drink]

                        segments = []
                        current_segment = []

                        # Compare with original UC areas to find non-overlapping regions
                        for t, y_min, y_max in zip(times_post, min_post, max_post):
                            
                            other_UC_times = np.array(UC_data[k_exp_true][k_obs]["Time"])
                            other_UC_min = np.array(UC_data[k_exp_true][k_obs]["Min"])
                            other_UC_max = np.array(UC_data[k_exp_true][k_obs]["Max"])
                            
                            # Find closest time point in other experiment
                            idx_other = np.argmin(np.abs(other_UC_times - t))
                            other_min = other_UC_min[idx_other]
                            other_max = other_UC_max[idx_other]
                            
                            # Check if uncertainty bands overlap
                            if (y_max < other_min or y_min > other_max): 
                                current_segment.append(t)
                            else:
                                if len(current_segment) > 0:
                                    segments.append(current_segment)
                                    current_segment = []
                        
                        # Add the last segment if it ends at the last point
                        if len(current_segment) > 0:
                            segments.append(current_segment)

                        # Draw green lines for each non-overlapping segment
                        y_min = max(0, ax.get_ylim()[0])
                        y_max = ax.get_ylim()[1]
                        y_0 = (y_max - y_min) * INPUT_RECTANGLE_HIGHT
                        y_1 = (y_max - y_min) * (1 - INPUT_RECTANGLE_HIGHT)
                        
                        for segment in segments:
                            if len(segment) > 0:
                                ax.hlines(y=y_0, xmin=segment[0], xmax=segment[-1], color='green', linewidth=2)
                                ax.hlines(y=y_1, xmin=segment[0], xmax=segment[-1], color='green', linewidth=2)
                
                # if there are labels in the legend - add the legend
                if len(ax.get_legend_handles_labels()[1]) > 0:
                    ax.legend(facecolor='none', edgecolor='none', fontsize=FONT_SIZE_LEGEND)

    for fig_num, figure in figs.items():
        for annotation_counter, pos in enumerate(sorted(figure["axs"].keys())):
            set_annotation(figure["axs"][pos], annotation_counter+1)
        
        # %% add legend for man
        figure["axs"][101] = figure["fig"].add_subplot(4, 4, 4)
        ax = figure["axs"][101]

        # empty the axis to get a blank canvas
        create_legend_empty_axis(
            ax, sim_labels   = ["Simulation man", "Simulation woman", "Simulation alternative scenario"], 
            c_lines          = [[255, 125, 0], [255, 0, 125], [128, 128, 128]], 
            c_errors         = [[0, 0, 0]], 
            c_individuals    = [],
            uncertainties    = True, 
            show_drink_patch = True)

        ax.plot([], [], color=rgb_255_to_float([0, 255, 0]), linestyle=None, label="Region of detection")
        # add the legend
        ax.legend(facecolor='none', edgecolor='none', fontsize=FONT_SIZE_LEGEND, loc='upper right')
        
        fig = figure["fig"]
        fig.tight_layout()
        if fig_num in fig_names:
            fig.savefig(f"./figures/{fig_names[fig_num]}.png", dpi=300)
            fig.savefig(f"./figures/{fig_names[fig_num]}.svg")
        else:
            print(f"Not saving figure as figure number {fig_num} was not provided in input 'fig_names'")
