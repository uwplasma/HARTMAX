# References

The versioned benchmark manifest is `benchmarks/provenance.json`. It records the
exact repository evidence, checksums for local literature artifacts, and the
tests and workflows that consume each source.

Core references used by the implemented models and validation contracts include:

- U. Müller and L. Bühler, *Magnetofluiddynamics in Channels and Containers*,
  Springer, 2001 — inductionless duct equations, wall effects, and canonical
  Hartmann/Shercliff/Hunt regimes.
- J. Hartmann, “Hg-Dynamics I. Theory of the laminar flow of an electrically
  conductive liquid in a homogeneous magnetic field,” *Det Kgl. Danske
  Videnskabernes Selskab, Mathematisk-fysiske Meddelelser* 15(6), 1937,
  [PDF](https://gymarkiv.sdu.dk/MFM/kdvs/mfm%2010-19/mfm-15-6.pdf) — the
  Hartmann profile between plates of the first-run check and the channel tests.
- J. A. Shercliff, “Steady motion of conducting fluids in pipes under
  transverse magnetic fields,” *Mathematical Proceedings of the Cambridge
  Philosophical Society* 49, 1953, 136–144,
  [doi:10.1017/S0305004100028139](https://doi.org/10.1017/S0305004100028139) —
  the insulating rectangular duct, the series behind the Shercliff anchors.
- J. A. Shercliff, “The flow of conducting fluids in circular pipes under
  transverse magnetic fields,” *Journal of Fluid Mechanics* 1, 1956, 644–666,
  [doi:10.1017/S0022112056000421](https://doi.org/10.1017/S0022112056000421) —
  the insulating circular pipe that `validation.pipe` solves.
- J. C. R. Hunt, “Magnetohydrodynamic flow in rectangular ducts,” *Journal of
  Fluid Mechanics* 21, 1965, 577–590,
  [doi:10.1017/S0022112065000344](https://doi.org/10.1017/S0022112065000344) —
  the duct with thin conducting Hartmann walls, the series behind the Hunt anchors.
- R. V. Birikh, “Thermocapillary convection in a horizontal layer of liquid,”
  *Journal of Applied Mechanics and Technical Physics* 7(3), 1966, 43–44,
  [doi:10.1007/BF00914697](https://doi.org/10.1007/BF00914697) — the return flow
  under a surface temperature gradient, the anchor of the free-surface test. Its
  form under a field normal to the surface is solved in the test itself from
  `u'' - Ha^2 u = dp/dx`.
- H. Ben Hadid and B. Roux, “Thermocapillary convection in long horizontal
  layers of low-Prandtl-number melts subject to a horizontal temperature
  gradient,” *Journal of Fluid Mechanics* 221, 1990, 77–103,
  [doi:10.1017/S0022112090003494](https://doi.org/10.1017/S0022112090003494) —
  when a slot's core reaches that profile.
- J. Priede and G. Gerbeth, “Hydrothermal wave instability of
  thermocapillary-driven convection in a transverse magnetic field,” *Journal
  of Fluid Mechanics* 404, 2000, 211–250,
  [doi:10.1017/S0022112099007144](https://doi.org/10.1017/S0022112099007144) —
  the braked return flow as a jet in the Hartmann layer at the surface.
- L. Bammou, K. El Omari, S. Blancher, Y. Le Guer, B. Benhamou, and T. Mediouni,
  “A numerical study of the longitudinal thermoconvective rolls in a mixed
  convection flow in a horizontal channel with a free surface,”
  [arXiv:1206.1398](https://arxiv.org/abs/1206.1398), 2012, Table 1, which
  tabulates H. C. Kuhlmann and S. Albensoeder, *Physical Review E* 77, 2008,
  036303 (surface speed -304.27, Nusselt number 4.363 on 211 x 211 points),
  J. Xu and A. Zebib, *Journal of Fluid Mechanics* 364, 1998, 187–209 (-305,
  4.36), and B. M. Carpenter and G. M. Homsy, *Physics of Fluids A* 2, 1990,
  137–149 (-296, 4.33 and 4.36) — the Nusselt number and surface speed of the
  thermocapillary square cavity at Prandtl number 1 and Reynolds number 1e4,
  which the free surface is compared with.
- A. Zebib, G. M. Homsy, and E. Meiburg, “High Marangoni number convection in a
  square cavity,” *Physics of Fluids* 28, 1985, 3467–3476,
  [doi:10.1063/1.865300](https://doi.org/10.1063/1.865300) — the flat surface
  as the limit of small capillary number.
- J. A. Shercliff, “Fluid motions due to an electric current source,” *Journal
  of Fluid Mechanics* 40, 1970, 241–250,
  [doi:10.1017/S0022112070000150](https://doi.org/10.1017/S0022112070000150),
  and V. Bojarevičs, J. A. Freibergs, E. I. Shilova, and E. V. Shcherbinin,
  *Electrically Induced Vortical Flows*, Kluwer, 1989,
  [doi:10.1007/978-94-009-1163-5](https://doi.org/10.1007/978-94-009-1163-5) —
  the flow a current drives through its own field, the field
  `core3d.self_field` returns.
- J. R. Clem, “Field and current distributions and ac losses in superconducting
  strips,” [arXiv:0909.1351](https://arxiv.org/abs/0909.1351), 2009, Appendix B —
  the field of a uniform current in a bar of rectangular section, which the
  self-field of a uniform current reproduces.
- N. Weber, V. Galindo, F. Stefani, T. Weier, and T. Wondrak, “Numerical
  simulation of the Tayler instability in liquid metals,” *New Journal of
  Physics* 15, 2013, 043034,
  [doi:10.1088/1367-2630/15/4/043034](https://doi.org/10.1088/1367-2630/15/4/043034) —
  a Biot-Savart solver for a cuboid of liquid metal; the instability needs the
  induced field, which is left out here.
- W. Herreman, C. Nore, P. Ziebell Ramos, L. Cappanera, J.-L. Guermond, and
  N. Weber, “Numerical simulation of electrovortex flows in cylindrical fluid
  layers and liquid metal batteries,” *Physical Review Fluids* 4, 2019, 113702,
  [doi:10.1103/PhysRevFluids.4.113702](https://doi.org/10.1103/PhysRevFluids.4.113702) —
  the self-field scale and the surface elevation under a current.
- R. J. LeVeque, *Finite Volume Methods for Hyperbolic Problems*, Cambridge
  University Press, 2002,
  [doi:10.1017/CBO9780511791253](https://doi.org/10.1017/CBO9780511791253) —
  the modified equation of first-order upwind, the diffusivity the scalar test
  measures.
- J.-L. Thiffeault, “Using multiscale norms to quantify mixing and transport,”
  *Nonlinearity* 25, 2012, R1–R44,
  [doi:10.1088/0951-7715/25/2/R1](https://doi.org/10.1088/0951-7715/25/2/R1) —
  variance and the norms that stay meaningful without diffusion.
- M.-J. Ni, R. Munipalli, N. B. Morley, P. Huang, and M. A. Abdou, “A current
  density conservative scheme for incompressible MHD flows at a low magnetic
  Reynolds number. Part I: On a rectangular collocated grid system,” *Journal of
  Computational Physics* 227, 2007, 174–204,
  [doi:10.1016/j.jcp.2007.07.025](https://doi.org/10.1016/j.jcp.2007.07.025),
  and M.-J. Ni, R. Munipalli, P. Huang, N. B. Morley, and M. A. Abdou, “Part
  II: On an arbitrary collocated mesh,” *ibid.* 205–228,
  [doi:10.1016/j.jcp.2007.07.023](https://doi.org/10.1016/j.jcp.2007.07.023) —
  the current-conservative electric scheme of `hartmax.ops` and the published
  Shercliff and Hunt tables of the validation pages.
- M.-J. Ni and J.-F. Li, “A consistent and conservative scheme for
  incompressible MHD flows at a low magnetic Reynolds number. Part III: On a
  staggered mesh,” *Journal of Computational Physics* 231, 2012, 281–298,
  [doi:10.1016/j.jcp.2011.08.013](https://doi.org/10.1016/j.jcp.2011.08.013) —
  the staggered-mesh scheme whose total-Lorentz-force identity `tests/test_core3d.py` checks.
- T. Boeck, D. Krasnov, and E. Zienicke, “Numerical study of turbulent
  magnetohydrodynamic channel flow,” *Journal of Fluid Mechanics* 572, 2007,
  179–188,
  [doi:10.1017/S0022112006003673](https://doi.org/10.1017/S0022112006003673) —
  the Hartmann-channel domains and Table 1 of the channel presets and tests.
- D. Krasnov, O. Zikanov, and T. Boeck, “Comparative study of finite difference
  approaches in simulation of magnetohydrodynamic turbulence at low magnetic
  Reynolds number,” *Computers & Fluids* 50, 2011, 46–59,
  [doi:10.1016/j.compfluid.2011.06.015](https://doi.org/10.1016/j.compfluid.2011.06.015)
  — the spanwise-field turbulent channel of the
  [channel validation](../validation/channel_turbulence.md).
- D. Krasnov, O. Zikanov, and T. Boeck, “Numerical study of magnetohydrodynamic
  duct flow at high Reynolds and Hartmann numbers,” *Journal of Fluid Mechanics*
  704, 2012, 421–446,
  [doi:10.1017/jfm.2012.256](https://doi.org/10.1017/jfm.2012.256) — the
  laminar duct columns of Table 2 and the sine-blend grid.
- O. Zikanov, D. Krasnov, Y. Li, T. Boeck, and A. Thess, “Patterned turbulence
  in spatially evolving magnetohydrodynamic duct and pipe flows,” *Theoretical
  and Computational Fluid Dynamics* 28, 2014, 319–334,
  [doi:10.1007/s00162-013-0317-y](https://doi.org/10.1007/s00162-013-0317-y)
  — the laminar duct friction factors at Re 3000.
- K. Zhao and O. Zikanov, “Instabilities and turbulence in magnetohydrodynamic
  flow in a toroidal duct prior to transition in Hartmann layers,” *Journal of
  Fluid Mechanics* 692, 2012, 288–316,
  [doi:10.1017/jfm.2011.513](https://doi.org/10.1017/jfm.2011.513) — the
  friction error against the cells in the Hartmann layer.
- D. Krasnov, A. Akhtari, O. Zikanov, and J. Schumacher, “Tensor-product-Thomas
  elliptic solver for liquid-metal magnetohydrodynamics,” *Journal of
  Computational Physics* 474, 2023, 111784,
  [doi:10.1016/j.jcp.2022.111784](https://doi.org/10.1016/j.jcp.2022.111784)
  — the thin-wall condition folded into a tensor-product elliptic solve (ADR 0005).
- B. F. Picologlou, C. B. Reed, P. V. Dauzvardis, and J. S. Walker, “Experimental and analytical investigations of
  magnetohydrodynamic flows near the entrance to a strong magnetic field,” CONF-860652-31, Argonne National Laboratory,
  1986, [OSTI 7163280](https://www.osti.gov/servlets/purl/7163280). The ALEX pipe's pressure taps.
- T. Q. Hua, J. S. Walker, B. F. Picologlou, and C. B. Reed, “Three-dimensional
  MHD flows in rectangular ducts of liquid-metal-cooled blankets,” Argonne
  National Laboratory report ANL/FPP/TM-228, 1988,
  [OSTI 6789158](https://www.osti.gov/biblio/6789158) — the inertialess
  core-flow equations, the side-layer closure and the ANL fringe reference of
  `validation.coreflow`.
- J. S. Walker, “Magnetohydrodynamic flows in rectangular ducts with thin
  conducting walls. Part I,” *Journal de Mécanique* 20, 1981 — the fully
  developed thin-wall limits.
- C. Mistrangelo et al., *Fusion Engineering and Design* 173, 2021, 112795 —
  the `N^(-1/3)` inertial correction to inertialess pressure drops.
- C. Mistrangelo, L. Bühler, S. Smolentsev, A. Tassone, G. G. Fonfría et al.,
  “A code-to-code benchmark for magneto-convection in a horizontal duct,”
  *Nuclear Fusion* 65, 2025, 116006,
  [doi:10.1088/1741-4326/ae0800](https://doi.org/10.1088/1741-4326/ae0800) —
  the heated conducting duct of the [Mistrangelo benchmark](../validation/mistrangelo.md).
- S. Molokov and A. Politis, *Fusion Engineering and Design* 209, 2024, 114688
  — the core-flow model of a circular pipe.
- S. Smolentsev et al., “An approach to verification and validation of MHD
  codes for fusion applications,” *Fusion Engineering and Design*,
  [doi:10.1016/j.fusengdes.2014.04.049](https://doi.org/10.1016/j.fusengdes.2014.04.049).
- S. Smolentsev, R. Moreau, L. Bühler, and C. Mistrangelo, “MHD thermofluid
  issues of liquid-metal blankets,” *Fusion Engineering and Design*, 2010,
  [doi:10.1016/j.fusengdes.2010.02.038](https://doi.org/10.1016/j.fusengdes.2010.02.038).
- S. Smolentsev, “Physical background, computations and practical issues of
  the magnetohydrodynamic pressure drop in a fusion liquid metal blanket,”
  *Fluids* 6, 2021, 110,
  [doi:10.3390/fluids6030110](https://doi.org/10.3390/fluids6030110) — the
  thin-layer friction law of an insulated rectangular duct behind the duct
  design law.
- R. Nishio, M. Kondo, T. Tanaka, and N. Oono-Hori, “Experimental and analytical
  investigations to reduce MHD pressure drop for liquid LiPb fusion blanket
  systems,” *Nuclear Materials and Energy* 44, 2025, 101965,
  [doi:10.1016/j.nme.2025.101965](https://doi.org/10.1016/j.nme.2025.101965) —
  the fixed-area optimum aspect ratio of an insulated duct, before the duct
  design law stated it.
- R. K. Shah and A. L. London, *Laminar Flow Forced Convection in Ducts*,
  Advances in Heat Transfer, Supplement 1, Academic Press, 1978 — the H2 and
  uniform-wall-temperature values of the square duct gated in the tests, and the
  rectangular-duct H1 fit and the Graetz problem of the heat-transfer figures.
- S. Chandrasekhar, *Hydrodynamic and Hydromagnetic Stability*, Clarendon
  Press, 1961 — the onset of convection between rigid plates, with and without
  a vertical field (Ch. II and IV); his rigid-plate values are quoted from
  A. Basak and K. Kumar, “A model for Rayleigh–Bénard magnetoconvection,”
  [arXiv:1508.02493](https://arxiv.org/abs/1508.02493), 2015, Table I.
- U. Burr and U. Müller, “Rayleigh–Bénard convection in liquid metal layers
  under the influence of a horizontal magnetic field,” *Journal of Fluid
  Mechanics*, 2002 — the field's alignment of convection rolls shown in the
  convection movie.
- M. J. Bluck, M. J. Wolfendale and A. J. Marquis, “An analytical solution to
  the heat transfer problem in Shercliff flow,” *International Journal of Heat
  and Mass Transfer* 86, 2015, 542–549 (accepted manuscript in Imperial
  College's Spiral repository) — the published H1 and H2 Nusselt numbers of
  the square insulating duct in the
  [MHD Nusselt campaign](../validation/mhd_nusselt.md).
- I. Celik et al., “Procedure for estimation and reporting of uncertainty due
  to discretization in CFD applications,” *Journal of Fluids Engineering* 130,
  2008, [doi:10.1115/1.2960953](https://doi.org/10.1115/1.2960953) — the
  three-grid observed-order and Grid Convergence Index reporting convention.
- S. Patankar and D. Spalding, “A calculation procedure for heat, mass and
  momentum transfer in three-dimensional parabolic flows,” *International
  Journal of Heat and Mass Transfer* 15, 1972,
  [doi:10.1016/0017-9310(72)90054-3](https://doi.org/10.1016/0017-9310(72)90054-3)
  — the segregated pressure-linked momentum-correction foundation used by the
  B2 steady iteration.
- J. van Doormaal and G. Raithby, “Enhancements of the SIMPLE method for
  predicting incompressible fluid flows,” *Numerical Heat Transfer* 7, 1984,
  [doi:10.1080/01495728408961817](https://doi.org/10.1080/01495728408961817)
  — consistent momentum-diagonal pressure correction and convergence economy.
- J. Sommeria and R. Moreau, “Why, how, and when, MHD turbulence becomes
  two-dimensional,” *Journal of Fluid Mechanics* 118, 1982,
  [doi:10.1017/S0022112082001177](https://doi.org/10.1017/S0022112082001177) —
  basic Q2D Hartmann-friction closure.
- A. Pothérat, J. Sommeria, and R. Moreau, “An effective two-dimensional model
  for MHD flows with transverse magnetic field,” *Journal of Fluid Mechanics*
  424, 2000,
  [doi:10.1017/S0022112000001944](https://doi.org/10.1017/S0022112000001944) —
  higher-order Q2D corrections and model limits.
- J. Tithof, B. Suri, R. K. Pallantla, R. O. Grigoriev, and M. F. Schatz,
  “Bifurcations in a quasi-two-dimensional Kolmogorov-like flow,” *Journal of
  Fluid Mechanics* 828, 2017, 837–866,
  [doi:10.1017/jfm.2017.553](https://doi.org/10.1017/jfm.2017.553) — the
  critical Reynolds number of the [Q2D anchors](../validation/q2d.md).
- ALEX results, “A comparison of measurements from a round and a rectangular
  duct with 3-D code predictions,” 1987 — Benchmark B1/B2 pressure and flow
  observables.
- B. Wynne et al., “FreeMHD: Validation and verification of the open-source,
  multi-domain, multi-phase solver for electrically conductive flows,”
  *Physics of Plasmas* 32, 2025,
  [doi:10.1063/5.0230242](https://doi.org/10.1063/5.0230242) — the
  [FreeMHD source](https://github.com/PlasmaControl/FreeMHD) supplies the
  independent finite-volume implementation used by the executable comparison.
- M. K. Jung et al., “Extension of a multi-region free-surface MHD solver
  beyond the inductionless approximation,” 2026,
  [arXiv:2606.18745](https://arxiv.org/abs/2606.18745) — FreeMHD2 resolves the
  induced field with a divergence-free vector-potential formulation and
  validates free-surface response against LMX-U. This establishes full
  induction and free surfaces as an external high-fidelity boundary rather
  than an HARTMAX runtime target.
- T. Hua et al., “MHD capabilities in SAM and NekRS for fusion liquid metal
  blanket applications,” *Fusion Engineering and Design* 230, 2026,
  [doi:10.1016/j.fusengdes.2026.115888](https://doi.org/10.1016/j.fusengdes.2026.115888)
  — reduced system models, high-order GPU CFD, and ALEX square/round-duct
  validation define important independent comparison targets.
- C. Moreno, A. Bader, and P. Wilson, “ParaStell: parametric modeling and
  neutronics support for stellarator fusion power plants,” *Frontiers in
  Nuclear Engineering* 3, 2024,
  [doi:10.3389/fnuen.2024.1384788](https://doi.org/10.3389/fnuen.2024.1384788)
  — the external CAD/neutronics boundary for future stellarator blanket-design
  coupling.
- D. Panici et al., “The DESC stellarator code suite. Part 1. Quick and
  accurate equilibria computations,” *Journal of Plasma Physics* 89, 2023,
  [doi:10.1017/S0022377823000272](https://doi.org/10.1017/S0022377823000272)
  — differentiable, high-accuracy stellarator equilibrium and the natural
  upstream field/geometry boundary for liquid-metal design constraints.
- P. Fischer et al., “NekRS, a GPU-accelerated spectral element Navier--Stokes
  solver,” *Parallel Computing* 114, 2022,
  [doi:10.1016/j.parco.2022.102982](https://doi.org/10.1016/j.parco.2022.102982)
  — the reference for production GPU-resident high-order CFD and strong-scaling
  evidence.
- H. Walker and P. Ni, “Anderson acceleration for fixed-point iterations,”
  *SIAM Journal on Numerical Analysis* 49, 2011,
  [doi:10.1137/10078356X](https://doi.org/10.1137/10078356X) — residual-window
  acceleration, its linear-GMRES relationship, and the basis for treating
  history depth, scaling, regularization, and safeguarding as numerical
  algorithm choices rather than arbitrary tuning.
- A. Griewank and A. Walther, “Algorithm 799: Revolve: An implementation of
  checkpointing for the reverse or adjoint mode of computational
  differentiation,” *ACM Transactions on Mathematical Software* 26, 2000,
  [doi:10.1145/347837.347846](https://doi.org/10.1145/347837.347846) — the
  time/memory checkpointing principle used by bounded trajectory adjoints.
- H. Zhang and A. Constantinescu, “PETSc TSAdjoint: a discrete adjoint ODE
  solver for first-order and second-order sensitivity analysis,” 2019,
  [arXiv:1912.07696](https://arxiv.org/abs/1912.07696) — discrete transient
  adjoints and checkpoint scheduling for large time-dependent simulations.
- [Optimistix adjoint documentation](https://docs.kidger.site/optimistix/api/adjoints/)
  — the distinction between implicit derivatives of converged solves and
  checkpointed derivatives of finite solver iterations.
- D. Kochkov et al., “Machine learning–accelerated computational fluid
  dynamics,” *PNAS* 118, 2021,
  [doi:10.1073/pnas.2101784118](https://doi.org/10.1073/pnas.2101784118) —
  traceable finite-volume and pseudospectral CFD kernels on accelerators.
- D. Bezgin, A. Buhendwa, and N. Adams, “JAX-Fluids 2.0: Towards HPC for
  differentiable CFD of compressible two-phase flows,” *Computer Physics
  Communications* 308, 2025,
  [doi:10.1016/j.cpc.2024.109433](https://doi.org/10.1016/j.cpc.2024.109433)
  — multi-accelerator differentiation and scaling evidence for a broader CFD
  class.
- I. Yashchuk, “Bringing PDEs to JAX with forward and reverse modes automatic
  differentiation,” [arXiv:2309.07137](https://arxiv.org/abs/2309.07137) —
  implicit tangent and adjoint equations for composing converged PDE solves
  with JAX programs.
- The JAX documentation on
  [gradient checkpointing](https://docs.jax.dev/en/latest/301/remat.html),
  [distributed arrays](https://docs.jax.dev/en/latest/201/sharding.html), and
  [autodiff with sharding](https://docs.jax.dev/en/latest/301/sharding-ad.html)
  — current memory/parallel semantics used to design HARTMAX acceptance tests.

Each numerical result should cite the HARTMAX version/commit and the specific
benchmark source used for its physical claim.

## Related codes

- φ-PICT ([upb-sciml/phiPICT](https://github.com/upb-sciml/phiPICT),
  Apache-2.0): a differentiable, GPU-accelerated PISO solver for hydrodynamic
  and MHD flows in PyTorch and CUDA, described in J. Becktepe, D. Krasnov,
  N. Thuerey, J. Schumacher, and S. Peitz, “Sample-efficient control of
  magnetoconvective flows via differentiable simulation,” 2026,
  [arXiv:2611.18008](https://arxiv.org/abs/2611.18008). The closest code to
  HARTMAX in aim: differentiable liquid-metal MHD on GPUs.
- FreeMHD ([PlasmaControl/FreeMHD](https://github.com/PlasmaControl/FreeMHD),
  MIT): the open-source multi-domain, multi-phase OpenFOAM solver for
  electrically conductive flows of Wynne et al. 2025, above.
- GridapMHD.jl ([gridapapps/GridapMHD.jl](https://github.com/gridapapps/GridapMHD.jl),
  MIT): a finite-element solver for steady inductionless MHD in Julia, after
  L. Li, M.-J. Ni, and W. Zheng, “A charge-conservative finite element method
  for inductionless MHD equations. Part II: A robust solver,” *SIAM Journal on
  Scientific Computing* 41, 2019, B816–B842,
  [doi:10.1137/19M1260372](https://doi.org/10.1137/19M1260372).

## Citing HARTMAX

Cite the release you used. `CITATION.cff` in the repository holds the details, GitHub's "Cite this
repository" button exports them, and this is the BibTeX entry:

```bibtex
@software{hartmax,
  author = {Jorge, Rogerio},
  title  = {HARTMAX: JAX-native inductionless liquid-metal magnetohydrodynamics},
  url    = {https://github.com/uwplasma/HARTMAX},
  license = {MIT}
}
```
