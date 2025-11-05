import matplotlib.pyplot as plt

from functions.plot_functions import (plot_manus_figures,
                                     plot_sensitivity, plot_DT_prediction)
from functions.utils import load_best_parameters


def plot_results(model, sims, estimation_data, validation_data, sims_prediction, data_prediction):

    theta = load_best_parameters(
        f"./results/{model.name}", cost_key='f', model=model)

    # set Wang template to NaN
    validation_data["Wang_2022"]["Observables"]["UAC"]["Mean"] = [float('nan') for _ in range(len(validation_data["Wang_2022"]["Observables"]["UAC"]["Mean"]))]
    
    # %% plot manus figures
    fig_names_manus = {2:"Figure 2", 3:"Figure 3", 4:"Figure 4", 12:"Figure S2", 11:"Figure S1", 13:"Figure S3"}
    fig_validation = plot_manus_figures(theta, sims, {**estimation_data, **validation_data}, model, fig_names_manus)

    fig_names_sensitivity = {4: "Figure 4"}
    plot_sensitivity(theta, validation_data, model, fig_names_sensitivity, fig_validation)
    
    fig_names = {5: "Figure 5"}
    plot_DT_prediction(theta, sims_prediction, data_prediction, model, fig_names)

    # %% show all plots
    plt.show()
