"""Testing the trained models on held-out data.
  run_test.py       test loss on the held-out test_id shards of a sharded dataset (v1 and v2+ checkpoints)
  eval_rmse.py      held-out prediction error in physical units (N, N m), on eval_losses.py's windows
The trained models are flown in PX4 SITL / Gazebo and on the drone by ../../../flight_tests/ (the Isaac Gym closed loop,
claims.py and demo_gui.py were x500-era and were removed 2026-11-23)."""
