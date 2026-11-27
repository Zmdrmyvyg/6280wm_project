# Source attribution
- Official CIS6280 simulator and policy backbone: GMLR-Penn/cis6280-final-project,
  commit9540172640099ac764e3eeca52d09265dbb018fb. Official simulator Python,
  asset metadata and downloader are preserved under third_party/course;original
  THIRD_PARTY.md and package metadata are retained. Large hand meshes are fetched
  by the official downloader,not redistributed here. Backbone class bodies in
  policy/backbone.py are extracted unchanged,with import-only substitutions.
- MultiImageObsEncoder and required utility modules: real-stanford/diffusion_policy,
  commit5ba07ac6661db573af695b419a7947ecb704690520cf3ad6d26a,MIT license included.
  Only package import prefixes change;the encoder computation is preserved.
- FourierDynamics: selected cluster copy of penn-figueroa-lab/fourier_wm;
  exact source digest retained in provenance. This private project does not
  assign a new license to upstream code or redistribute the training dataset.
- DINOv2-small: facebook/dinov2-small;the source configuration and selected original
  frozen encoder checkpoint are included as private experiment assets.
