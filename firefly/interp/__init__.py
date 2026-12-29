"""Mechanistic analysis of open-weight models with transformers (needs torch + a GPU).

model.py      HookedModel: per-head outputs (input of o_proj) can be read and overwritten at the reply positions
patching.py   activation patching: which heads carry the crowd's time into the answer
ablation.py   mean-ablate head sets and measure P(crowd hour)
induction.py  standard induction scores and where heads attend on the boards
"""
