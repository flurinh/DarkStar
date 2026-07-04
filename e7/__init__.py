"""E7 — anchored, equivariant, competitive multi-scale slot autoencoder.

A ground-up redesign (spec: ../E7.md) that fixes the E6 failure modes structurally:
  DRIFT     → centroid anchor + anchor-relative featurization + canonical-frame recon
  COLLAPSE  → slot-attention COMPETITION (softmax over slots) + VICReg floors
  SMEAR     → per-level bandwidth + coarse→fine curriculum + residual reward bands

Self-contained in this folder; does NOT touch the e6* code. Built in phases (see DESIGN.md).
"""
