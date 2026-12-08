"""
orchestrator — orchestration of the study "Physics-constrained soft sensors for a CSTR subject to fouling and
catalyst deactivation".

The scientific code is in the packages cstr_simulation (reactor) and soft_sensors (estimators and analyses); this
package defines the folders (paths), the order of the steps (pipeline) and the command line (cli).

    from orchestrator import pipeline as pipe
    pipe.status()          # finished and pending steps
    pipe.run_all()         # runs the pending steps, resuming where it stopped
"""
__version__ = "1.0.0"
