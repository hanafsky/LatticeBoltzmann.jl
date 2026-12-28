# Literature reference values used in the validation and the status of their checks

This page lists the literature values used for validation in `scripts/`, `notebooks/`, `test/` and
`skills/`, with their sources and the status of the check against the source. The checks were made
on 2026-12-13. Tables of the papers are not reproduced; only the numbers used in the validation and
where they are in the source are given.

The status of a check is written with the following four words.

- **original source**: checked in the tables or equations of the paper itself (the published
  version, the author's accepted manuscript, or a preprint distributed by the authors).
- **official data**: checked on pages or data files distributed by the organizers of the benchmark.
  Values that we read off the organizers' data files ourselves are written **computed from official
  data**, and values that could not be obtained from the organizers' host and were checked on
  third-party copies are written **official data, checked on copies**.
- **secondary sources**: the source itself could not be reached; checked on reproductions or
  citations. The number of reproductions that agreed is given.
- **not checked**: could not be checked. Nothing has been filled in by guesswork.

## Summary

| Value | Source | Status | Used in |
|---|---|---|---|
| Centerline velocities of the lid-driven cavity (Re = 100, 400, 1000) | Ghia, Ghia & Shin, J. Comput. Phys. 48, 387 (1982), Table I, II | secondary sources (Table I: 2, Table II: 3 reproductions agree) | `test/validation.jl`, `scripts/02_taylor_green_cavity.jl` |
| Cylinder 2D-1: C_D = 5.57953523384, C_L = 0.010618948146 | FEATFLOW benchmark page (listed as the values of the spectral method of Nabh 1998) | official data (Nabh's report was not seen) | `scripts/07_cylinder_drag.jl`, `skills/latticeboltzmann-simulation-setup/scripts/cylinder_open_boundary.jl` |
| Ranges for cylinder 2D-1: C_D 5.57–5.59, C_L 0.0104–0.0110 | Schäfer & Turek (1996), Table 3 | original source | `scripts/07_cylinder_drag.jl` |
| Example results for cylinder 2D-2: C_Dmax 3.2200, C_Lmax 0.9859, St 0.30188 | Exemplary Results on the FEATFLOW page (Q2/P1disc, level 6, time step 1/200) | official data | `scripts/08_cylinder_vortex_shedding.jl` |
| High-accuracy values for cylinder 2D-2: C_Dmax 3.2274, C_Lmax 0.9866 (C_Lmin −1.0213), St 0.3018; with interpolated peaks and crossings 3.22739, 0.98658, −1.02129, 0.30184 | Data `bdforces_q2_lv6_dt4` of the FEATFLOW New reference results (2014) | computed from official data (the page gives no numbers) | `scripts/08_cylinder_vortex_shedding.jl`, `benchmark/openfoam/run_cylinder2d2.jl` |
| Ranges for cylinder 2D-2: C_Dmax 3.22–3.24, C_Lmax 0.99–1.01, St 0.295–0.305 | Schäfer & Turek (1996), Table 4 | original source | `scripts/08_cylinder_vortex_shedding.jl` |
| Drag K of a simple cubic array of spheres (2.008, 2.810, 4.292, 7.442 at φ = 0.027, 0.064, 0.125, 0.216) | Zick & Homsy, J. Fluid Mech. 115, 13 (1982), Table 2 | secondary sources (one line of reproduction; consistent within 0.8% with the expansion of Sangani & Acrivos) | `scripts/10_sphere_drag.jl` |
| Coefficients of the expansion for dilute arrays of spheres (1.7601, 1.5593, 3.9799, 3.0734) | Hasimoto (1959), Sangani & Acrivos (1982) | secondary sources (1) | `scripts/10_sphere_drag.jl` |
| Dissipation rate of the 3D Taylor-Green vortex at Re = 1600 (maximum 0.01286 at t = 8.97, and others) | Reference data `spectral_Re1600_512.gdiag` of the High-Order CFD Workshop (HiOCFD) | official data, checked on copies (the file could not be obtained from the original host; 3 third-party copies agree) | `scripts/19_turbulence_models.jl`, `scripts/15_cumulant_collision.jl` |
| Set-up and reference values of rising-bubble cases 1 and 2 | Hysing et al., Int. J. Numer. Meth. Fluids 60, 1259 (2009), Table I, XII, XVI | original source (also agrees with the data distributed by FEATFLOW) | `scripts/18_two_phase_flow.jl`, `skills/latticeboltzmann-simulation-setup/references/two-phase.md` |
| Rayleigh-Taylor set-up (At = 0.5, Re = 3000, Pe = 1000, Ca = 0.26) | Fakhari, Mitchell, Leonardi & Bolster, Phys. Rev. E 96, 053301 (2017), Sec. III B | original source (author's accepted manuscript) | `scripts/18_two_phase_flow.jl` |
| Rayleigh-Taylor set-up of He et al. (run without surface tension) | He, Chen & Zhang, J. Comput. Phys. 152, 642 (1999) | not checked | `scripts/18_two_phase_flow.jl` |
| Interpolation of Borrvall & Petersson `α = ᾱ q (1 − γ)/(q + γ)` | Borrvall & Petersson, Int. J. Numer. Meth. Fluids 41, 77 (2003) | secondary sources (2) | `src/topology.jl`, `scripts/20_topology_optimization.jl` |
| Volume fraction 0.25 of the pipe bend, volume fraction 1/3 of the double pipe and the positions of inflow and outflow | Same as above | secondary sources (2–3) | `scripts/20_topology_optimization.jl` |
| Double pipe: in a 1.5 × 1 domain the merging shape is the minimum and two straight pipes are a local solution | Same as above | secondary sources (2) | `scripts/20_topology_optimization.jl`, `skills/latticeboltzmann-simulation-setup/references/topology.md` |
| Double pipe: in a square domain the result is two pipes | Same as above | not checked (inferred from the description of a figure in a secondary source) | Same as above |
| Switching from `q = 0.01` to `q = 0.1` | Same as above | secondary sources (1) | `scripts/20_topology_optimization.jl` |
| The pipe bend curves because of inertia | Gersborg-Hansen, Sigmund & Haber (2005), Alexandersen (2023) | secondary sources (checked in Alexandersen; Gersborg-Hansen et al. not seen) | Same as above |
| Minimum-drag shape in Stokes flow (3D): the tips are tangent to a cone of apex angle 120° | Pironneau, J. Fluid Mech. 59, 117 (1973) | original source | `scripts/22_shape_optimization.jl`, `skills/latticeboltzmann-simulation-setup/references/shape-optimization.md` |
| Same (2D): interior angle of 102.5° at the tips | Richardson, Proc. R. Soc. Lond. A 450, 603 (1995) | secondary sources (1) | Same as above |
| Front end of a 2D body in Navier-Stokes flow: a 90° wedge | Pironneau, J. Fluid Mech. 64, 97 (1974) | original source | `scripts/22_shape_optimization.jl` |
| Initial condition of the double shear layer (κ = 80, δ = 0.05, perturbation δ sin 2π(x + 1/4)) and Re = 10000 | Minion & Brown, J. Comput. Phys. 138, 734 (1997) | secondary sources (1; this repository uses the same initial condition at Re = 30000) | `scripts/11_regularized_collision.jl`, `scripts/15_cumulant_collision.jl`, `scripts/19_turbulence_models.jl` |
| WALE constant (`C² ≈ 10.6 C_s²`, 0.55–0.6 for `C_s = 0.18`) | Nicoud & Ducros (1999) | not checked (docstring of `src/turbulence.jl`; only that `C = 0.325` is the OpenFOAM default was checked) | `src/turbulence.jl` |
| 3D deformation flow (a sphere of radius 0.15 placed at (0.35, 0.35, 0.35)) | LeVeque (1996) | not checked | `scripts/16_phase_field.jl` |
| Mean Nusselt number of a heated circular cylinder in cross flow, Re = 10, 20, 40 (Bharti, Chhabra & Eswaran 2007: 1.8623, 2.4653, 3.2825; Dennis, Hudson & Smith 1968: 1.8673, 2.5216, 3.4317; Lange, Durst & Breuer 1998: 1.8101, 2.4087, 3.2805; Soares et al. 2005: 1.86, 2.43, 3.20), the correlation of Sparrow, Abraham & Tong 2004 (3.0821 at Re = 40), and the drag coefficients of eight studies in the same table | Table 8 of arXiv:2403.02293 (Deka & Sen; Pr = 0.7 in that paper) | secondary sources (1; the original papers were not seen and their own Prandtl numbers were not checked) | `scripts/67_heated_cylinder.jl`, `docs/src/manual/heat_transfer.md`, `test/thermal.jl` |
| Mean Nusselt number of the same cylinder at Re = 20 and 40, Pr = 0.71 (Biswas & Sarkar 2009: 2.4483, 3.2351; Jafroudi & Yang: 2.433, 3.2; Apelt & Ledwich: 3.255 at Re = 40) | Table 2 of arXiv:2303.17562 (Singhal, Dutta & Kalita) | secondary sources (1) | `scripts/67_heated_cylinder.jl`, `docs/src/manual/heat_transfer.md` |
| Time-averaged Nusselt number of an isothermal circular cylinder at Re = 100, Pr = 0.7: 5.132 (Baranyi 2003, Table 1; C_D 1.346), 5.13 (Yang et al., arXiv:2501.00143, Table 8), 5.205 (Lee & Yoon 2026, Table 1; C_D 1.344), 5.02 (Deka & Sen, arXiv:2403.02293, Table 9; C_D 1.317); correlation of Churchill & Bernstein 1977 evaluated at the same point: 5.156 | the four papers named; the correlation as printed in arXiv:2511.07138 | original sources (4) for the simulations; the correlation from a secondary source (the 1977 paper was not seen) | `scripts/84_heated_cylinder_re100.jl`, `docs/src/manual/heat_transfer.md` |
| Interpolated anti-bounce-back for a fixed value at the wall distance `q` (both branches) | Eq. 27 of arXiv:2203.01316 (Gruszczyński & Łaniewski-Wołłk 2022), after Bouzidi, Firdaouss & Lallemand | original source for Eq. 27 (the preprint; the paper of Bouzidi et al. was not seen); the exactness for a linear profile is derived in `src/scalar.jl` | `src/scalar.jl` |
| Conjugate heat transfer with a heat capacity per node and a constant reference capacity `C₀`: the equilibrium and `k = C₀ c_s² (τ − 1/2)`, second order with the interface halfway between nodes | Korba & Li (2019), IntechOpen, chapter 67121, Eq. 17 ("Group 3"); arXiv:2410.23802, Eqs. 19 and 22 (the same structure with MRT) | original sources (the web version of the chapter, whose Eq. 17 seems to have the cases of rest and moving populations swapped in the extracted text; checked by the zeroth moment. The preprint) | `src/scalar_capacity.jl`, `docs/src/manual/heat_transfer.md` |
| Mean Nusselt number of a square cavity with a centred conducting square (ζ = 0.5, Pr = 0.71; k* = 0.2, 1, 5: 0.7069, 1.0000, 1.4138 at Ra = 0 and 4.6257, 4.5061, 4.3221 at Ra = 10⁵) | House, Beckermann & Smith, Numer. Heat Transfer A 18, 213 (1990), Table 2 | original source (their value for the empty cavity at Ra = 10⁵, Table 1, is 4.561 against 4.519 of de Vahl Davis, about 1 % higher) | `scripts/87_conjugate_heat.jl`, `test/conjugate_heat.jl`, `docs/src/manual/heat_transfer.md` |
| 16-bit storage formats FP16S and FP16C (bit layout, bias, range, rounding of the conversion), the bound of the shifted distributions, and which test flows 16-bit storage was found to work for | Lehmann, Krause, Amati, Sega, Harting & Gekle, Phys. Rev. E 106, 015308 (2022), Sec. II B, III A, IV, V, Tables I–II | original source (pp. 1–14 of the published version) | `src/storage.jl`, `scripts/62_storage16.jl`, `docs/src/manual/gpu.md` |

## Notes on each source

### Ghia, Ghia & Shin (1982)

- The tables of the original paper were not reached (the publisher's page is paywalled, and the
  DTIC report could not be obtained).
- In the following reproductions, the columns for Re = 100, 400 and 1000 agreed except at one point
  (Table I: two, the gist and OpenCMISS; Table II: three, the gist, musubi and roomate). The musubi
  file has typos that look like OCR errors (`O.12317`, `~0.36214`), so we take it to have been
  entered independently of the others, but whether the reproductions are independent of each other
  has not been checked.
  - ivan-pi's gists: Table I <https://gist.github.com/ivan-pi/3e9326d18a366ffe6a8e5bfda6353219>,
    Table II <https://gist.github.com/ivan-pi/caa6c6737d36a9140fbcf2ea59c78b3c>
  - `FluidMechanics/NavierStokes/LidDrivenCavity/doc/ghia.txt` in the OpenCMISS examples
    `OpenCMISS/examples` (Table I)
  - musubi (APES) `apes-suite/musubi-source`:
    `examples/fluid_incompressible/benchmark/LidDrivenCavity/LDC_Simple/referenceDatas/velocityY_GeometryCenter.txt` (Table II);
    `csv/Ghia82data_uy.csv` in `roomate/Lattice-Boltzmann-Method` (Table II)
- Points that disagree or are doubtful (excluded from the comparison):
  - Table II, Re = 1000, x = 0.9063: the gist gives −0.51500, musubi and roomate −0.51550.
  - Table II, Re = 400, x = 0.9063 (−0.23827): a note in the gist marks it as probably wrong. It
    also looks out of place next to the neighbouring points (−0.22847, −0.44993).
  - Table I, Re = 3200, y = 0.4531: the gist gives −0.86636 (inconsistent with the neighbouring
    points), OpenCMISS −0.086636 (a different number of digits from the other values). The value in
    the original was not checked (this repository does not use it).
- Measured (`scripts/02_taylor_green_cavity.jl`, U = 0.05, TRT): the largest difference, relative to
  the lid velocity, is 0.4–0.6% at Re = 100 for both N = 64 and 128; at Re = 400, 2% for N = 64 and
  0.8% for N = 128; at Re = 1000, 4% for N = 64 and 1.4% for N = 128.

### Schäfer & Turek (1996)

- Source: M. Schäfer, S. Turek, "Benchmark computations of laminar flow around a cylinder", in Flow
  Simulation with High-Performance Computers II (1996) (bibliographic data as given on the FEATFLOW
  page).
  Checked on the lower bound / upper bound rows of Table 3 (2D-1) and Table 4 (2D-2) of the PDF of
  the preprint version (<https://www2.karlin.mff.cuni.cz/~hron/NMMO403/dfg_benchmark_results.pdf>, a
  copy placed on a lecture page).
- FEATFLOW pages:
  - 2D-1 <https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark1_re20.html>
  - 2D-2 <https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/flow/dfg_benchmark2_re100.html>.
    Computed from the maximum and minimum of `bdforces_q2_lv6_dt4` in `20141124_dfg_bench2_official.zip`
    of the "New reference results" (t = 9–10, time step 1/1600, columns: time, drag coefficient, lift
    coefficient), and from the interval between the times at which the lift changes from negative to
    positive. Level 5 with time step 1/1600 gives 3.2266, 0.9862, 0.3019; level 6 with time step
    1/400 gives 3.2274, 0.9863, 0.3018.
- The high-accuracy C_Lmax (0.9866) lies outside the 1996 range (0.99–1.01). The range was set from
  the results of the groups that took part at the time, and is slightly off from later
  high-accuracy computations.
- Sign of the lift: in 2D-1 the signs of FEATFLOW (+0.0106) and `scripts/07_cylinder_drag.jl`
  (+0.0107–0.0109) agree, and in 2D-2 the relation |C_Lmin| > C_Lmax also agrees, so the maxima are
  compared with each other.

### Zick & Homsy (1982) and the dilute expansion

- The original paper (J. Fluid Mech. 115, 13–26) was not seen.
- Reproduction: the Basilisk test <http://basilisk.fr/src/test/spheres.c> (with a comment that the
  values are taken from Table 2), and its copy
  <https://basilisk.fr/sandbox/ghigo/src/test-stokes/spheres.c>. They are of the same line, so they
  count as one reproduction.
- Independent check: the expansion of Sangani & Acrivos (1982)
  `1/K = 1 − 1.7601 φ^(1/3) + φ − 1.5593 φ² + 3.9799 φ^(8/3) − 3.0734 φ^(10/3)` gives
  K = 2.008, 2.810, 4.289, 7.383, within 0.1% of the table up to φ = 0.125 and 0.8% off at
  φ = 0.216. The coefficients are quoted from a report on DNS of gas-solid flow (OSTI 1183009,
  equations (21), (22)); the original paper of Sangani & Acrivos was not seen.
  The same report puts the error of Zick & Homsy at about 2% at most.

### 3D Taylor-Green vortex at Re = 1600

- Reference data `spectral_Re1600_512.gdiag` (columns: time, kinetic energy, dissipation rate −dE/dt,
  enstrophy; U = L = 1, E(0) = 0.125). The original host
  <https://cfd.ku.edu/hiocfd/spectral_Re1600_512.gdiag> now returns HTML.
  The following copies were obtained, and the dissipation rates in the 2000 rows were checked to agree
  across all three:
  `Exec/RegTests/TG/refdata/` in `Pele-Suite/PeleC`, `examples/cc/taylor_green/data/` in
  `NVIDIA/cuDecomp`, and `data/ref/` in `slitvinov/dns`.
- The maximum of the dissipation rate is 0.012858 (t = 8.97). At t = 4, 6, 8, 9, 10, 12, 16 it is
  0.0021, 0.0055, 0.0104, 0.0129, 0.0113, 0.0084, 0.0036. E(10)/E(0) = 0.596.
- van Rees et al. (J. Comput. Phys. 230, 2794 (2011)) report a pseudo-spectral 512³ computation of
  the same problem, but its relation to the file above (whether it is the same computation) was not
  checked. The numbers are taken from the file above.

### Hysing et al. (2009)

- Source: Int. J. Numer. Meth. Fluids 60, 1259–1288. Checked on Table I (set-up), Table XII (case 1)
  and Table XVI (case 2) of the PDF of the published version
  (<https://www.karlin.mff.cuni.cz/~hron/NMMO403/1934_ftp.pdf>, a copy placed on a lecture page).
- Set-up: domain 1 × 2, a bubble of radius 0.25 placed at (0.5, 0.5), no-slip at the top and bottom,
  free-slip on the left and right (Sec. 2.2).
  Case 1: ρ₁ = 1000, ρ₂ = 100, μ₁ = 10, μ₂ = 1, g = 0.98, σ = 24.5 (Re = 35, Eo = 10).
  Case 2: ρ₂ = 1, μ₂ = 0.1, σ = 1.96 (Re = 35, Eo = 125). Re = ρ₁ √(gL) L / μ₁, Eo = ρ₁ g L² / σ, L = 2r₀.
- Case 1 (3 groups): minimum circularity 0.9011–0.9013 (t = 1.875–1.904), maximum rise velocity
  0.2417–0.2421 (t = 0.921–0.931), y_c(3) = 1.0799–1.0817.
- Case 2 (3 groups): minimum circularity 0.4647–0.5869 (t = 2.40 for TP2D, t = 3.0 for the other
  two), first maximum of the rise velocity 0.2502–0.2524 (t = 0.728–0.733), second maximum
  0.2393–0.2440 (t = 1.98–2.07), y_c(3) = 1.1249–1.1380.
- The values read from the data distributed by FEATFLOW
  <https://wwwold.mathematik.tu-dortmund.de/~featflow/en/benchmarks/cfdbenchmarking/bubble/bubble_reference.html>
  (`c1g1l7.txt` and others, the finest grid of each group) also agree with the above.

### Rayleigh-Taylor instability

- Sec. III B of the author's accepted manuscript of Fakhari et al. (2017)
  <https://link.aps.org/accepted/10.1103/PhysRevE.96.053301>:
  domain [0, L] × [−2L, 2L], walls at the top and bottom, periodic on the left and right, interface
  0.1 L cos(2πx/L) (equation (39)), At = 0.5, Re = ρ_H √(gL) L / μ_H = 3000, μ* = 1 (viscosity
  ratio), Ca = μ_H √(gL) / σ = 0.26, Pe = √(gL) L / M = 1000, ξ = 5, L = 256, time unit
  √(L/(g At)). This repository makes the kinematic viscosities equal (a μ ratio of 3), with
  interface width W = 4. The positions of the bubble and spike are given only in figures, with no
  table. Fakhari et al. have no run without surface tension.
- The author's accepted manuscript of Ren et al., Phys. Rev. E 94, 023311 (2016) uses the same
  domain, initial interface, Re and Pe.
- The original paper of He, Chen & Zhang (1999) was not seen.

### Borrvall & Petersson (2003)

- The original paper was not seen. Checked with the following secondary sources.
  - Papadopoulos, Farrell & Surowiec, "Computing multiple solutions of topology optimization problems"
    (arXiv:2004.11797): the interpolation `α(ρ) = ᾱ (1 − ρ(q+1)/(ρ+q))` (equation (2.1)),
    the double pipe set-up (γ = 1/3, ᾱ = 2.5 × 10⁴, q = 1/10, inflow and outflow centered at
    y = 1/4, 3/4 with width 1/6), and the existence of two solutions, a local and a global one.
    §4.2 shows that another minimum appears when the outflow has a natural boundary condition.
  - Papadopoulos & Süli, arXiv:2102.10408: the double pipe domain is (0, 3/2) × (0, 1) (Sec. 4.5 of
    Borrvall & Petersson); the local solution is described as two straight pipes and the global one
    as a double-ended-wrench shape (the merging shape).
  - Alexandersen, "A detailed introduction to density-based topology optimisation of fluid flow problems with
    implementation in MATLAB" (arXiv:2207.13695): the volume fraction 0.25 of the pipe bend,
    the volume fraction 1/3 of the double pipe, the merging in the domain of 1.5, the relation of the
    interpolation of Borrvall & Petersson to RAMP through the reciprocal of q,
    and that in Navier-Stokes flow the pipe bend curves as Re increases (Re = 10, 100, 500 from the
    maximum inflow velocity and the width. This paper says that Gersborg-Hansen et al. (2005) also
    treated the same problem, but that paper was not seen).
    This paper gives 25.67 (domain 1) and 27.64 (domain 1.5) as the objective values of Borrvall &
    Petersson, but this repository does not use them (the paragraph on the pipe bend appears to
    repeat the values of the double pipe).
  - Olesen, Okkels & Bruus (arXiv:physics/0410086): states that Borrvall & Petersson recommend
    solving with q = 0.01 and then solving again with q = 0.1.

### Pironneau and Richardson

- Pironneau, J. Fluid Mech. 59, 117–128 (1973) (doi:10.1017/S002211207300145X): in a 3D uniform flow,
  the minimum-drag body of fixed volume has conical front and rear tips of angle 120° (abstract).
  Montenegro-Johnson & Lauga (arXiv:1411.4783) also give a half-angle of 60°.
- Pironneau, J. Fluid Mech. 64, 97–110 (1974) (doi:10.1017/S0022112074002023): extends this to
  laminar (Navier-Stokes) flow and shows by a boundary-layer argument that the front end of the 2D
  minimum-drag body of fixed area is a 90° wedge (abstract, §4).
- Richardson, Proc. R. Soc. Lond. A 450, 603 (1995): obtained the optimal shape in 2D Stokes flow
  analytically. The interior angle of 102.5° at the tips is as stated by Hinton & Dalwadi,
  J. Fluid Mech. 1029, A45 (2026) (doi:10.1017/jfm.2026.11194). Richardson's original paper was not
  seen.

### Minion & Brown (1997)

- The original paper was not seen. From equation (13) and the text of Asinari et al., "Link-wise
  artificial compressibility method" (arXiv:1111.2142): u = tanh(k(y − 1/4)) (y ≤ 1/2),
  tanh(k(3/4 − y)) (y > 1/2), v = δ sin(2π(x + 1/4)), k = 80, δ = 0.05,
  Re = 1/ν = 10000 (domain [0, 1]², velocity unit 1). This repository uses the same initial
  condition with Re three times larger, 30000.

### Lehmann et al. (2022)

- Source: M. Lehmann, M. J. Krause, G. Amati, M. Sega, J. Harting and S. Gekle, "Accuracy and
  performance of the lattice Boltzmann method with 64-bit, 32-bit, and customized 16-bit number
  formats", Phys. Rev. E 106, 015308 (2022), 28 pages (doi:10.1103/PhysRevE.106.015308; received
  12 January 2022, published 26 July 2022). Checked on pages 1–14 of the PDF of the published version
  placed in the University of Bayreuth repository (<https://epub.uni-bayreuth.de/6559/>): sections
  I–VI and the beginning of the appendix. Pages 15–28 (the rest of the appendix with Table V and
  Figs. 18–21, and the references) were not read. A preprint is arXiv:2112.08926 under a different
  title ("On the accuracy and performance of the lattice Boltzmann method with 64-bit, 32-bit and
  novel 16-bit number formats", as listed by search results; the preprint itself was not compared).
- The code listings of the paper (Listings 1 and 2, conversion routines in OpenCL C from the authors'
  FluidX3D code) were deliberately not read, and neither was FluidX3D. `src/storage.jl` was written
  from the description in the text.
- DDF shifting (Sec. II B, Eqs. (1)–(4)): the distributions are stored as `f_i − w_i`, the equilibrium
  is computed in the shifted form (Eq. (3)) and the density as `Σ f_i^shifted + 1`. The paper states
  that shifting is "absolutely crucial" for 16-bit storage. This package has stored the distributions
  in this form since its rewrite (`src/collision.jl`).
- Range (Sec. II C, Eq. (6), Table I): in stable simulations `|f_i^shifted| ≲ 2 ρ δ^shifted`, with
  `δ^shifted` = 0.31 (D2Q9), 0.17 (D3Q19), 0.21 (D3Q27). A number range of ±2 then limits the density
  to `ρ < 6` for D3Q19 (about 3 for D2Q9 by the same bound).
- Formats (Sec. III A, Fig. 2, Table II):
  - FP16S: IEEE-754 FP16 scaled by 2^-15 (equivalent to an exponent bias of 30), range ±1.999023,
    smallest normal 1.864464e-9. Conversion by the hardware FP16 conversion after (before) a
    multiplication by 2^15 (2^-15).
  - FP16C: 1 sign, 4 exponent and 11 mantissa bits, bias 15, range ±1.999512, smallest normal
    6.103516e-5, smallest denormal 2.980232e-8, truncation error 4.9e-4. No NaN and Inf. Conversion
    from FP32: the sign is kept; 1 is added at the bit 0x00000800 before the 12 low mantissa bits
    are truncated (rounding to nearest, ties away from zero in magnitude); the exponent is lowered
    by 127 − 15 = 112; denormals are shifted with the same kind of rounding; values above the range
    saturate (described as an optional safety measure). All of these are as implemented here.
- Results with DDF shifting (Sec. IV): Poiseuille flow in a cylinder (Figs. 4–6): the 16-bit error
  rises with the channel radius, earlier for FP16 and FP16S than for FP16C, and FP16C is "almost
  always superior to FP16S, especially at higher Re". 2D Taylor-Green vortices (Fig. 8): the kinetic
  energy decays as in FP32 and stops at a plateau near the square of the truncation error of the
  format. Karman vortex street (Figs. 9–10), lid-driven cavity at Re = 1000 (Fig. 11) and a raindrop
  impact (Figs. 14–15): 16-bit results agree with FP32/FP64 to within small deviations (in the
  cavity, in the fourth digit); low-vorticity noise in the vortex street is visible with FP16 and
  FP16S and much reduced with FP16C. A capsule in shear flow (Fig. 13): FP16C deviates
  insignificantly from FP64, the other 16-bit formats noticeably. Without DDF shifting the 16-bit
  formats fail.
- Performance (Sec. V): the memory traffic per node and step falls from 9q to 5q bytes (Table IV),
  a theoretical speedup of 80% for D3Q19, which was reached on most GPUs with FP16S. FP16C needs
  integer-heavy conversion in software; it ran efficiently on most GPUs with high arithmetic
  throughput relative to their memory bandwidth.
