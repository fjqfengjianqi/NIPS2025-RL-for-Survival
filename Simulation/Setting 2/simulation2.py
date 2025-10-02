from env2 import *
# Simulation of Nonlinear Environment

if __name__ == "__main__":
    seed = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    # 1) Aalen Additive Model
    train_all_for_mode(mode='aalen', seeds=seed, save_prefix="results_aah")

    # 2) CoxPH Model
    train_all_for_mode(mode='cox', seeds=seed, save_prefix="results_cox")

    # 3) Liu Expectation Model
    train_all_for_mode(mode='km', seeds=seed, save_prefix="results_t")
