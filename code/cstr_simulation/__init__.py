"""
cstr_simulation — closed-loop CSTR of Pilario and Cao (2018) in Python.

    cstr_parameters     plant, noise, disturbance and fault parameters (from the paper and the Simulink model)
    cstr                the simulator (RK4 with stiffness-limited step, vectorised over data sets)
    verify_simulator    step 1: verification of the simulator           -> run()
    generate_datasets   step 2: every simulated data set of the study   -> run(n_processes)
    stability_analysis  step 3: closed-loop stability under catalyst decay -> run()
    simulate_and_plot   minimal example (one simulation, one figure)    -> run(fault)
"""
