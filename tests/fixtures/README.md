Truncated output from a real OpenFOAM 12 run of the synthetic-jet case
(coarse mesh, Re = 316.2, L0/d = 17.5, H/d = 7, two cycles):

- `stripFlux.dat`, `slotConv.dat`: first rows of two surfaceFieldValue files.
- `gradTMean_patch`, `C_patch`: the boundaryField of the cycle-mean grad(T)
  field and of the cell-centre field C (internalField replaced by a uniform value).

Used by the parser tests.
