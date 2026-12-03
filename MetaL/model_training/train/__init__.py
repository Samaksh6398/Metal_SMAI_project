"""TRAINING only (validation is validation/validate.py, testing is test/run_test.py; the shared window code is
../shard_windows.py):
  train_model_v1.py           model v1 on a single .npz (the 10k data: the model on the drone)
  train_model_v1_sharded.py   model v1 on the sharded 30k data (pool of shards in memory; --selftest checks the window path)
  train_model_v2.py           model v2 (rigid-body prior from the transformer, smoothness penalty) on the 30k data
  train_with_valcurve.py      model v1 training that also logs a validation curve
Every --eval-every steps the sharded trainers call validation/validate.py (val loss on the fixed val windows), save a
checkpoint, and keep the one with the best validation loss as the final model."""
