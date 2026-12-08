"""
soft_sensors — the six estimators (MB, PLS, M1–M4) and the analyses of the study.

Library modules:  soft_sensor_config, data_preparation, estimators, metrics, progress
Step modules (each one has run(), called by orchestrator.pipeline):
    hyperparameter_search          step 4
    final_training_evaluation      step 5 (30 replicates, scenarios S1–S4)
    lifecycle_daily_analyses       step 6 (one analysis per day, slow catalyst decay)
    sensitivity_analyses           step 7
    s5_catalyst_decay              step 8 (S5)
    statistics_figures             step 9 (Wilcoxon tests and figures of the paper)
"""
