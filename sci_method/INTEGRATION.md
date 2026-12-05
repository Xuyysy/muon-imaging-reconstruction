# Research integration V2

Status: isolated **candidate integration baseline**; not new science or a main merge.
Read the live [research state](https://github.com/Xuyysy/muon-imaging-reconstruction/blob/research/context/research_context/STATE.json) first.

- Scientific code/archives: inherited reviewed stage-1 `7626414945133244d39842abd45cfc7033f700be`.
- CI: inherited `f40c286719cd15aedb79d4ce306ed1dde76bbbc4` with integration push trigger added.
- Paper notes: copied the four exact blobs from `edd82917b020ed4e0c497bc2ca926ae046522e13`; no changes to claims or historical data.
- Geant4 identity audit: separate `1d3ed8cd6ba366d23596c7ca32ba654df14dc921`. Not integrated as a production repair; new physics data remain gated on a reviewed input contract.
- No new research, training, Geant4 simulation, or changed statistical threshold. CI is limited to the existing stage-1 tests and evidence checks. A green build is not scientific acceptance.
- Use immutable SHA for scientific starts and cite the corresponding source; verify CI and diff before treating this candidate as a stable engineering base. Do not merge `main` without separate approval.
- Keep new studies on separate branches; admit reviewed implementation and documentation incrementally after scope review. Freeze future manuscript versions by SHA; create tags/releases only for approved milestones. Do not publish new research evidence or private material solely for synchronization.

