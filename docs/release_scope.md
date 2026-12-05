# Release scope and implementation record

The requested export is a standalone directory for later GitHub publication. Three image-attention inference methods are exposed: inter, intra, inter+intra. Inter is the default at the CLI and model level. LIBERO and LIBERO-Plus use the same evaluation client with separate pinned external repositories and environments. Weights, additional ablation snapshots and private experiment artifacts are excluded.

Implementation sequence: export allowlisted OpenPI source and the selected research implementation; retain upstream licenses and trace sources; provide explicit method selection; remove machine-specific paths; isolate benchmark dependencies/configuration; document installation and evaluation; check CLI contracts and numerical model execution; generate a source manifest and an opt-in upload helper. GitHub publication is deferred to the user.

Validation covers CLI behavior, model token configuration and small-model numerical smoke tests. Full checkpoint evaluation remains a separate reproduction step, as recorded in `VALIDATION.md`.
