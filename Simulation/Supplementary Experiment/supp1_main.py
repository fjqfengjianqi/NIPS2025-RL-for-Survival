from stage_env import *
# Supplementary Experiment with different stage

if __name__ == "__main__":
    seed = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    stages = [10, 20, 30, 40, 50] 
    num_people = 1000

    # 1) Aalen Additive Model
    train_all_for_mode(mode='aalen', seeds=seed, save_prefix="results_aah", stages=stages, num_people=num_people)

    # 2) CoxPH Model
    train_all_for_mode(mode='cox', seeds=seed, save_prefix="results_cox", stages=stages, num_people=num_people)

    # 3) Liu Expectation Model
    train_all_for_mode(mode='km', seeds=seed, save_prefix="results_t", stages=stages, num_people=num_people)
