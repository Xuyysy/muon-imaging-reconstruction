# Initial external research triage (2026-12-05)

Not a systematic review, new scientific evidence, or an approved research direction.
The reviewed science pointer remains 7626414945133244d39842abd45cfc7033f700be.
No external code copied or executed.

## Directly inspected repositories

- [NAMT, snapshot 35b91bf](https://github.com/zhizhengzhao/NAMT/tree/35b91bf75ed50ed279c0ce973ac458193c543dea): [contrast.py](https://github.com/zhizhengzhao/NAMT/blob/35b91bf75ed50ed279c0ce973ac458193c543dea/namt/contrast.py), [instrument_response.py](https://github.com/zhizhengzhao/NAMT/blob/35b91bf75ed50ed279c0ce973ac458193c543dea/namt/instrument_response.py), [calibration.py](https://github.com/zhizhengzhao/NAMT/blob/35b91bf75ed50ed279c0ce973ac458193c543dea/namt/calibration.py). This version sums conditional coordinate Gaussian log likelihoods at each shared momentum scale and integrates that scale; it is not an unconditional independent-coordinate model. It fits a structured instrument response using blank hits and loads frozen calibrations. Compare exact paper version with code release, not mixed benchmark numbers. Source inspection alone does not establish that other versions or related work lack statistical guarantees. [Preprint record](https://arxiv.org/abs/2606.20180).
- [Muograph](https://github.com/MaximeLagrange/muograph): reusable conventional reconstruction/data-analysis baseline candidate; inspect compatible geometry and inputs before use.
- [muTRec](https://github.com/rughade/muTRec-algorithm): GMTE curved trajectory and JAX processing, [JAP 2025](https://doi.org/10.1063/5.0278370). Path modeling comparator, not a claimed general replacement.
- [TomOpt](https://github.com/GilesStrong/tomopt): [2024 paper](https://doi.org/10.1088/2632-2153/ad52e7), task-specific detector design; direct prior art for geometry optimization.
- [MST_NN](https://github.com/zahraadaher/MST_NN): repository describes Gaussian-NLL probabilistic 3D U-Net and propagated PoCA uncertainty; no independent check of uncertainty coverage, paper status or performance.
- [mu-Net simulation](https://github.com/jedlimlx/Muons-Data-Generation), [reconstruction](https://github.com/jedlimlx/Muon-Tomography-AI): simulation/data separation and learned reconstruction comparators. No code reuse without license/compatibility review.

## Scientific options and gate

- Proposed first: task-specific reliable structure detection in low statistics with finite independent calibration. Start with a physically defensible null and restricted ROI contrast, classical exact scale tests when applicable, likelihood/profile/independent-calibration alternatives. Evaluate power at controlled type-I error; account for candidate selection if locations searched. Full conditional covariance may be a useful comparator to NAMT diagonal conditional covariance, but joint angle/displacement covariance has longstanding prior art ([Schultz 2007](https://pubmed.ncbi.nlm.nih.gov/17688203/)). No novelty claim from covariance alone. Upstream noisy-track conditioning and calibration transfer are unresolved.
- Alternative: detectability and resolution limits under realistic path coverage and acquisition constraints. [MINT 2026](https://doi.org/10.1016/j.nima.2026.171923) already addresses small-object detectability and resolution; TomOpt already covers task-based geometry design. Need distinct estimand, controlled error and independent validation, not merely new Fisher maps or a finer grid.
- Physics/data reliability is a prerequisite: primary-track contract, momentum/kinetic-energy alignment, non-Gaussian tails and credible instrument model. No simulated claim presented as field validation.
- Stop or redirect if exact/classical tests adequately solve the proposed problem, if effective power collapses under plausible nuisance/calibration, if closest work already establishes the claim, or if required data cannot be obtained. Do not train H1/H2 by default. Existing negative results retained.
- Next: restricted read-only mathematical and literature feasibility; no new simulations, training, threshold freeze, or direction change approved here.

The 2026 MINT paper and [short-time U-Net work](https://doi.org/10.1016/j.nima.2026.171797) also increase competition for generic neural enhancement. This triage does not establish a publishable contribution.
