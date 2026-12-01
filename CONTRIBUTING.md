# Contributing to HARTMAX

Contributions are welcome when they preserve HARTMAX's central rule: evidence comes
before a validation, differentiability, or performance claim.

## Before changing code

1. Read [plan.md](plan.md) for the current milestone and scope boundary.
2. Check the [documentation index](docs/index.md),
   [example catalog](examples/catalog.toml), and
   [benchmark matrix](docs/validation/index.md) for the capability's stability
   and existing unit, verification, and workflow evidence.
3. Discuss changes that alter equations, normalization, boundary conditions,
   benchmark tolerances, or the stable API in a GitHub issue before implementation.

## Development setup

```bash
git clone https://github.com/uwplasma/HARTMAX.git
cd HARTMAX
uv venv
uv pip install -e '.[dev,docs]'
```

Run the conservative change-aware gate while developing, then the complete
covered gate for release qualification:

```bash
.venv/bin/python scripts/run_full_test_suite.py --changed-from HEAD
.venv/bin/python scripts/run_full_test_suite.py
```

The first command skips global coverage because a selected subset cannot
measure it honestly. Draft PRs retain applicable metadata/architecture checks;
numerical jobs begin when marked ready for review and rerun on subsequent updates.
Ready PRs run disjoint `--tier unit --no-coverage` and
`--tier regression --no-coverage` selections, with execution budgets of four and
seven minutes, leaving setup time within the five/eight-minute targets. Queue
latency is reported separately. Main/release qualification retains at least 95%
combined line/branch coverage and a 600-second local budget. Documentation,
package, external-link, Docker, production-mesh, and accelerator gates run only
when their boundary changes or at scheduled/release qualification. New or
changed logic should have complete branch coverage unless a documented
numerical or platform constraint prevents it.

## Evidence required with a capability

Every shipped capability needs:

- a deterministic unit/branch test;
- a physical invariant, manufactured solution, analytical comparison, or other
  verification test;
- a public-API workflow test;
- equations, units, assumptions, supported parameter envelope, and failure
  behavior in the documentation;
- provenance and checksums for external reference data.

Production-size sweeps, Docker solvers, accelerators, and clusters run in their
named external lanes. Their parsers, schemas, small fixtures, and failure paths
remain in the portable gate.

## Support and security

Use GitHub Discussions or an issue for installation questions, reproducible
bugs, and proposed capabilities. Include the HARTMAX commit, Python/JAX versions,
platform and device, the smallest reproducer, expected and observed behavior,
and relevant residual or conservation diagnostics. Research-stage features are
supported only within their documented evidence envelope.

Report vulnerabilities through GitHub's private security-advisory interface for
`uwplasma/HARTMAX`; never publish exploit details, credentials, or private data in an
issue. Security fixes target the latest release and `main`. Treat user-provided
TOML, NPZ, CSV, JSON, VTK, and external-solver data as untrusted input.

## Benchmarks and tolerances

Freeze a versioned benchmark specification before examining production results.
Never relax a tolerance retrospectively to obtain a pass. A threshold may change
only when reference uncertainty, discretization analysis, or a corrected physical
definition justifies it, with before-and-after evidence retained.

The specialised B1/B2 lane and the extruded fringing solver are kept at the tag
`lmx-b2-lane-v1` (plan decision D2, step 4.6), with their tests; they are not on
`main`. Specifications, reference data and provenance stay in
`src/hartmax/data/benchmarks` and `benchmarks/provenance.json`, and
`validation/freemhd.py` (at most 600 lines) runs the FreeMHD comparison. The
tag is not a production-validation claim or a release.

## Pull requests

Keep each pull request reviewable and identify:

- the plan package it advances;
- public behavior and numerical contracts changed;
- focused and complete test commands and results;
- benchmark records regenerated or intentionally unchanged;
- documentation, migration, and provenance updates;
- cold/warm timing and memory effects for solver changes.

Do not commit generated fields, movies, meshes, build products, or large figure
bundles. Use the release-asset process documented in the developer guide.

## Authorship and credit

Authorship is based on substantive intellectual contribution, not repository
access, job title, or funding alone. Publications should discuss authorship early
and use the CRediT taxonomy to record conceptualization, methodology, software,
validation, analysis, data curation, visualization, supervision, and writing.
Code and data contributions that do not meet a publication's authorship criteria
must still receive appropriate acknowledgement and repository credit. Conflicts
are resolved by the maintainers using the contribution record and the target
venue's authorship policy.
