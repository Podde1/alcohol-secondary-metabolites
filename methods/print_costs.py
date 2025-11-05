from functions.sim_functions import f_cost
from functions.utils import load_best_parameters

PRINT_COST = False

def print_costs(model, sims, estimation_data, validation_data, chi2_thresholds, status=''):
    theta = load_best_parameters(f"./results/{model.name}", cost_key='f', model=model)

    cost_estimation = f_cost(theta, sims, estimation_data, model, print_costs=PRINT_COST)
    cost_validation = f_cost(theta, sims, validation_data, model, print_costs=PRINT_COST)

    if status == 'initial':
        print(f"Initial best solution")
    elif status == 'optimized':
        print(f"Best solution")
    
    print("\n##### Estimation costs #####")
    print(f"Estimation cost: {cost_estimation:.5f}")
    
    if cost_validation > 0:
        print("\n##### Validation costs #####")
        print(f"Validation cost: {cost_validation:.5f}\n")
    
    if status == 'optimized':
        print(
            f"\nEstimation cost: {cost_estimation:.5f} passes the chi2-threshold: {chi2_thresholds['estimation']:.5f} - ({bool(cost_estimation < chi2_thresholds['estimation'])})")
        print(
            f"\nValidation cost: {cost_validation:.5f} passes the chi2-threshold: {chi2_thresholds['validation']:.5f} - ({bool(cost_validation < chi2_thresholds['validation'])})\n")
