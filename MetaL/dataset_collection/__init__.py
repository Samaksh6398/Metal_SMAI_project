"""Everything that makes the training data (moved together 2026-11-22):

  collect_pickdrop_v1.py   collector for model v1's dataset (one fixed payload per episode; drone_10k / x500 pipelines)
  collect_pickdrop_v2.py   collector for model v2's dataset (pick + drop mid-flight; drone_30k_pickdrop pipeline)
  trajectory_library.py    the v2 drone + arm trajectory families
  controllers.py           the controllers that fly the simulated drones (LeeCollector, AerialGymLeeCollector, ...)
  build_dataset.py         raw .h5 log -> training .npz (runs builder.py)
  builder.py               sensor noise + the drone's filters + labels H_true / H_meas
  sim/                     the simulator side: Aerial Gym adapter, sim_setup (builds the env), scenario (random drones,
                           wind, trajectories), the SimAdapter interface
Shared with training and the flight code, so NOT here: MetaL/measurement.py, MetaL/filters.py.
"""
