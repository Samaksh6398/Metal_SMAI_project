"""Validation: the numbers used to compare and select trained models.
  validate.py       val loss on the fixed val windows of a sharded dataset (called by the trainers; standalone: any checkpoint)
  eval_losses.py    train / validation / test loss with exactly the training objective, on fixed seeded windows
  plot_valcurve.py  the training + validation curve (from train_with_valcurve.py's outputs)"""
