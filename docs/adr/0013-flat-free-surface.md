# 0013 — A flat free surface, a driven current and a passive scalar

Status: proposed 2026-12-04. It amends the non-goals of `plan.md` Section 1 and
step H9.4, and records the scope of step H7.10 (#364).

Basis:

- #364 at `b623110` (2026-12-04): `Wall(slip=True)` and `ChannelProblem.slip`,
  `ThermalProblem.marangoni`, `electric_conditions` with `boundary_current`, and
  `scalar_diffusivity`, with the limits of the model stated on the thermal page.
- A review of #364, whose refusals and records this ADR's pull request adds.
- `plan.md` Section 1 lists free surfaces as a non-goal; H9.4 calls them a
  separate capability qualified against FreeMHD or a liquid-wall experiment.

**DF1. In scope: a flat, fixed free surface, a driven current and a passive scalar.**

- The surface is a wall end with no flow through it and no tangential stress
  but the thermocapillary one, `marangoni * grad_s T`.
- A normal current can be driven through insulating ends, closed by a grounded
  end or summing to zero, under the imposed field.
- A passive scalar is carried by the fluxes of the heat.

Reason: these are linear additions to the step and its boundary conditions.
They keep the fast solves, and they have exact anchors: thermocapillary and
buoyant core flow with and without a field, and the electrode power balance.

**DF2. Out of scope.** Surface deformation (tracking, capillarity, surface
waves), wetting and contact lines, evaporation, phase change and the induced
magnetic field (finite Rm; Rm ≪ 1 stays). A field supplied in
`magnetic_field`, the current's own field included, is still imposed. H9.4's
separate capability is the deforming surface of this list.

**DF3. A free surface has no wall.** A slip end takes no thin, resolved or
solid wall, and a driven current is refused beside conducting walls. A
conducting bottom under a free top takes resolved `layers`, since the thin-wall
conductance is one number per axis. In an inflow-outflow duct the scalar's
inlet value is zero.

Consequences:

- The evidence is verification, and the thermocapillary cavity is compared with published codes (see the
  amendment below). No experiment is compared until H9.4 or a pool study names one.
- Amended by #366: the thermocapillary cavity is compared with published codes,
  Kuhlmann and Albensoeder (2008), Xu and Zebib (1998) and Carpenter and Homsy
  (1990) as Bammou et al. (2012) tabulate them. No experiment is compared.
- The model applies where the deflection estimates on the thermal page are
  small against the depth, and where the imposed field dominates the current's
  own.
- The source grows by about 490 lines (#364, net). It is a loan under DH15 and is
  counted in the audit's budgets.
