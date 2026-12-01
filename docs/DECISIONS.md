# Decisions and deviations

Every default taken where the specification left a choice, and every deviation
from it, is listed here with the reason. Entries are in the order they were made.

## Setup

- **Reused code.** Modules were copied and adapted (no cross-repository
  dependency) from the author's earlier projects `pcm-heatsink-surrogate` and
  `pcm-bayescal`: the typed YAML configuration loader, the content-addressed
  result cache, the thread-pool runner with retries and per-run logs, the
  OpenFOAM function-object parsers, the Gaussian-process wrapper, the Sobol
  sensitivity wrapper, the plotting style, and the template-rendered README with
  its consistency check.
- **Cores.** The machine has 2 physical cores (4 hardware threads, Intel
  i7-6820HQ, 15 GB RAM). The default of physical cores minus one would leave a
  single core; 3 concurrent serial runs were used instead, by the author's choice.
- **Git and GitHub.** Commits use the author's configured git identity. The
  repository is created private under the authenticated GitHub account.
