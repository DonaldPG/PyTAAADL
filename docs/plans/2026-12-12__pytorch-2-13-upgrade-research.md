# PyTorch 2.6 to 2.13 upgrade research

Date: 2026-12-12

## Summary

The initial source review identified reproducibility, MPS behavior, and
checkpoint compatibility as the main risks. Subsequent upgrade validation
and its findings are recorded below.

## Platform and dependency support

- The [PyTorch 2.13.0 PyPI metadata](https://pypi.org/pypi/torch/2.13.0/json)
  lists Apple Silicon wheels for Python 3.11 and 3.12, tagged for macOS 14 or
  later. This machine reports macOS 27.2.1, Python 3.11.15, and available MPS;
  that meets the wheel's platform tag, but does not prove runtime compatibility.
- The project currently uses NumPy 1.26.4. No official source reviewed here
  guarantees that its NumPy interoperability works with torch 2.13; test
  `torch.from_numpy` and tensor-to-NumPy conversions.

## Potential changes

- PyTorch explicitly does not guarantee identical results across releases or
  between CPU and GPU, even with the same seed
  ([reproducibility guidance](https://docs.pytorch.org/docs/2.13/notes/randomness.html)).
  Existing runs may yield different scores or selections after an upgrade.
  The [2.13 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.13.0)
  describe changes to many MPS kernels, including random operations, and new
  alerts for nondeterministic MPS algorithms. These make MPS testing important,
  but do not by themselves prove this project will fail.
- The [2.12 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.12.0)
  state that all MPS tensors now use unified memory; performance can change.
  The 2.13 release removes named-tensor APIs, and 2.7 changes the default device
  for `Tensor.new_tensor()` ([2.13 notes](https://github.com/pytorch/pytorch/releases/tag/v2.13.0),
  [2.7 notes](https://github.com/pytorch/pytorch/releases/tag/v2.7.0)).
  No direct use of those APIs was identified in the active code search.
- The project saves model, optimizer, random-generator, and normalizer state
  ([training.py](../../pytaaadl_rl/training.py)) and records the torch version
  in environment metadata ([artifacts.py](../../pytaaadl_rl/artifacts.py)).
  Recording a version is not a compatibility guarantee: test both inference
  and resume using copies of representative 2.6 checkpoints. Do not assume that
  mixed-version resume continues identically, or that a checkpoint saved by
  2.13 can be loaded by 2.6.

## Security

GitHub reports that [GHSA-63cw-57p8-fm3p](https://github.com/advisories/GHSA-63cw-57p8-fm3p)
affects the `weights_only=True` loader before 2.10.0. Upgrading to 2.13
addresses that advisory, but the project's loader explicitly uses
`weights_only=False` ([experiments.py](../../pytaaadl_rl/experiments.py)).
The [PyTorch loading documentation](https://docs.pytorch.org/docs/2.13/generated/torch.load.html)
warns against loading untrusted data; upgrading alone does not make unrestricted
pickle loading safe. Load only trusted checkpoints.

The GitHub dependency alerts also include other torch advisories. This note
does not establish that the upgrade resolves every alert or every security
issue.

## Recommended validation before adoption

1. Keep the existing environment and run artifacts intact; test the candidate
   version in a separate environment with the supported Python versions.
2. Run the synthetic test suite, including MPS-specific training and checkpoint
   tests, and exercise NumPy conversion.
3. Load copies of representative existing checkpoints for inference and test
   resume on copied artifacts; compare against the original environment.
4. Compare a small fixed-seed synthetic training run and selected outputs on
   CPU and MPS. Treat numerical differences as findings, not automatic proof of
   a defect; avoid tuning against locked-holdout data.
5. If practical, follow with a user-controlled representative training run
   using a separate output directory. Review performance, memory, model outputs,
   and compatibility before updating the primary environment.

## Subsequent upgrade validation

- The project environment was upgraded to torch 2.13.0 on Python 3.11.
  Deterministic MPS training initially failed on advanced-index backward;
  masked selection and CPU pairwise-loss computation address this failure.
- A synthetic torch 2.6 CPU checkpoint matched inference and one-step resume
  under 2.13. A synthetic MPS checkpoint loaded and matched inference and loss
  within `rtol=1e-4`, `atol=1e-5`, but its resumed sampled action order
  changed from `(1, 2)` to `(2, 1)`. Resuming across versions is therefore
  not guaranteed to reproduce an earlier training trajectory.
- No full training run or representative existing production checkpoint was
  tested. Python 3.12 and non-MPS platforms were not tested.
