"""Model training, validation and testing, as separate code (2026-11-22):

  train/              TRAINING only: train_model_v1.py, train_model_v1_sharded.py, train_model_v2.py, train_with_valcurve.py
  validation/         VALIDATION: validate.py (val loss on the fixed val windows; the trainers call it every --eval-every
                      steps to keep the best checkpoint; standalone it scores any checkpoint), eval_losses.py, plot_valcurve.py
  test/               TESTING on held-out data: run_test.py (test loss on the test_id shards, never used for selection),
                      eval_rmse.py
  shard_windows.py    the data path the three share: shards -> fixed windows -> the window loss
The model itself (model.py, model_rbc.py, estimator.py, runtime.py, ...) stays in the MetaL/ root: flight_tests/tools/
update_model.py copies those files to the drone as they are.
"""
