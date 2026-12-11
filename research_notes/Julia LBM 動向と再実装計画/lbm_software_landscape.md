# LBM Software Landscape (Julia and non-Julia), state as of 2026-12-11

Method note: repository metadata (stars, forks, last commit, latest release, licence, contributor count, registry versions) was read directly from the GitHub API on 2026-12-11. "Last commit" = newest commit on the default branch; "pushed" = newest push to any branch. Contributor counts are what the GitHub contributors endpoint returned (capped at 100, and it can undercount). Feature lists come from each project's README/docs and are therefore self-reported unless stated otherwise. MLUPS = million lattice updates per second.

## Which Julia LBM projects exist, and is any of them production usable?

### Takeaway
No Julia LBM package is production usable as a general-purpose solver today. The only registered, documented, peer-reviewed one (Swalbe.jl) is a niche thin-film solver; Trixi.jl's LBM is a small DG-based side feature; everything else is single-author, unregistered, undocumented, or dormant. The package name `LatticeBoltzmann` is not taken in the General registry.

### Cited Findings

Registry status (verified against JuliaRegistries/General on 2026-12-11)
- `Swalbe` is registered, latest registered version 1.0.6. No `Versions.toml` exists for `LatticeBoltzmann`, `LBMengine`, `Lattice`, `JuSwalbe`, `TrixiLBM`, `LBM` or `LaBolt`. — [General registry](https://github.com/JuliaRegistries/General)
- A code search of the registry for `Package.toml` entries containing "Boltzmann" returned only Boltzmann, BoltzmannMachines, BoltzmannMachinesPlots, AugmentedPoissonBoltzmann, BoltzmannCollisionIntegral, RestrictedBoltzmannMachines(+HDF5), StandardizedRestrictedBoltzmannMachines: none is a lattice Boltzmann fluid solver. A search for "LBM" returned nothing. — [General registry](https://github.com/JuliaRegistries/General)
- Related registered kinetic-theory packages (not LBM): KitBase 0.9.33 and Kinetic 0.7.10. — [General registry](https://github.com/JuliaRegistries/General)

Swalbe.jl (thin-film / shallow-water LBM)
- 31 stars, 7 forks, 5 contributors, MIT, created 2020-11-16, last default-branch commit 2026-09-21, last push 2026-10-29, latest release v1.0.6 on 2025-05-13. — [Zitzeronion/Swalbe.jl](https://github.com/Zitzeronion/Swalbe.jl)
- Scope is thin liquid films and droplets (approximates the thin film equation with a shallow-water-type LBM), not Navier-Stokes in general. Registered (`] add Swalbe`), has Documenter docs (dev), CI, codecov, and a JOSS paper (doi 10.21105/joss.04312). The README states the earlier C/C++ OpenACC code was abandoned when the project moved to Julia. — [Swalbe.jl README](https://github.com/Zitzeronion/Swalbe.jl)
- Depends on CUDA.jl directly (compat `CUDA = "5, 6"`), not on KernelAbstractions; no MPI dependency in Project.toml. — [Swalbe.jl Project.toml](https://github.com/Zitzeronion/Swalbe.jl/blob/master/Project.toml)

Trixi.jl LBM equations
- Trixi.jl itself: 740 stars, 175 forks, 60 contributors, MIT, latest release v0.18.9 on 2026-12-09, last commit 2026-12-11. README lists "Lattice-Boltzmann equations (D2Q9 and D3Q27 schemes)", multithreading, MPI, and forward-mode AD via ForwardDiff.jl. — [trixi-framework/Trixi.jl](https://github.com/trixi-framework/Trixi.jl)
- `LatticeBoltzmannEquations2D(; Ma, Re, collision_op=collision_bgk, ...)` implements D2Q9 as a set of advection equations discretised with DGSEM (LB-DGSEM following Min & Lee 2011 and a 2018 Cologne master's thesis); BGK is the default collision operator. This is an off-lattice DG formulation, not classical stream-and-collide. — [lattice_boltzmann_2d.jl](https://github.com/trixi-framework/Trixi.jl/blob/main/src/equations/lattice_boltzmann_2d.jl)
- Only seven LBM example elixirs exist: constant, Couette, lid-driven cavity (tree and structured), LBM-Euler coupled, 3D constant, 3D Taylor-Green vortex. — [Trixi.jl examples](https://github.com/trixi-framework/Trixi.jl/tree/main/examples)
- The LBM equation files were last touched 2026-11-26, by a repo-wide typo-fix commit (#3502), i.e. maintenance only. — [Trixi.jl commit history](https://github.com/trixi-framework/Trixi.jl/commits/main/src/equations/lattice_boltzmann_2d.jl)
- Trixi GPU support is recent and mesh-specific: "Initial GPU support for P4estMesh 2D and 3D using simple KernelAbstractions kernels" (PR #2590, closed 2025-09-29); parabolic RHS on GPU for P4estMesh in PRs #3314/#3328 (2026-10). — [Trixi.jl PR #2590](https://github.com/trixi-framework/Trixi.jl/pull/2590)

LatticeBoltzmann.jl variants on GitHub (all unregistered)
- albers-btu/LatticeBoltzmann.jl: 0 stars, 1 contributor, 66 commits, MIT, created 2026-09-07, last commit 2026-10-19, version `1.0.0-DEV`. Dependencies include KernelAbstractions, CUDA, Adapt, Atomix, StaticArrays, WriteVTK, HDF5, Unitful. README is only a CI badge. The example list shows a wide feature set: lid-driven cavity 2D/3D, channel, flow past cylinder, vortex shedding, dam break 2D/3D (free surface), Rayleigh-Benard, Stefan problem, evaporation, thermocapillary, Allen-Cahn two-phase droplets, and laser powder-bed fusion / directed energy deposition melt-pool cases. Internal design docs mention esoteric-pull streaming, TRT and KBC collision, and reference FluidX3D-style compile-time flags. — [albers-btu/LatticeBoltzmann.jl](https://github.com/albers-btu/LatticeBoltzmann.jl)
- 0xBachmann/LatticeBoltzmann.jl: 1 star, MIT, last push 2025-01-05, version 0.1.0. 3D thermal LBM (D3Q15/19/27, BGK, second population for temperature, Boussinesq) built on ParallelStencil.jl + ImplicitGlobalGrid.jl + CellArrays.jl with MPI multi-GPU. Docs report about 292 GB/s effective memory throughput on one P100 on Piz Daint and a 4-GPU 738x358x360 run; no MLUPS given. Only simple bounce-back boundaries; the author notes a validation discrepancy in the critical Rayleigh number. — [0xBachmann docs](https://0xbachmann.github.io/LatticeBoltzmann.jl)
- MarkRedeman/LatticeBoltzmann.jl: 6 stars, 1 contributor, last commit 2020-02-22, "A practical framework for the study of Lattice Boltzmann Models". Dormant. — [MarkRedeman/LatticeBoltzmann.jl](https://github.com/MarkRedeman/LatticeBoltzmann.jl)
- hanafsky/LatticeBoltzmann.jl (the requester's own): 0 stars, MIT, last push 2026-12-06. — [hanafsky/LatticeBoltzmann.jl](https://github.com/hanafsky/LatticeBoltzmann.jl)

Other Julia LBM codes
- LBMengine.jl: 3 stars, 1 contributor, MIT, created 2024-06-11, last commit 2026-09-09, version 0.1.0, no releases. README badge "status: in development"; scope "simulation of spherical microswimmers" (master's thesis, Tecnologico de Monterrey). README states "there's no documentation for this project". Separate `src/cpu` and `src/gpu` code trees using CUDA.jl directly; test file is 22 bytes. Installed by URL, not registered. — [david16correa/LBMengine.jl](https://github.com/david16correa/LBMengine.jl)
- OPEN_Ludwig / OpenLUDWIG: 16 stars, 7 forks, 1 contributor, AGPL-3.0, created 2026-02-01, last commit 2026-02-09 (v1.10 in README). Claims D3Q27, cumulant collision, WALE LES, wall-modelled LES, block-structured multi-level refinement, Bouzidi interpolated bounce-back from STL, compressibility correction and thermal DDF, CUDA via KernelAbstractions with CPU fallback, VTK output, surface force integration. Run as scripts (`julia --project=src`), requires Julia 1.12+. — [flt-acdesign/OpenLUDWIG](https://github.com/flt-acdesign/OpenLUDWIG)
- Related later repos: r-acad/OPEN_Ludwig (1 star, single commit date 2026-05-27, "D3Q27/D3Q39 ... Entropic KBC + Recursive Regularization ... multi-level AMR + Bouzidi IBM") and r-acad/OpenAeroLab_alpha_01 (2 stars, AGPL-3.0, created 2026-11-01, last commit 2026-12-10, "Aero Lab and Airfoil Lab CFD workbenches with Julia LBM solvers, AMR meshing"). — [r-acad/OPEN_Ludwig](https://github.com/r-acad/OPEN_Ludwig); [r-acad/OpenAeroLab_alpha_01](https://github.com/r-acad/OpenAeroLab_alpha_01)
- lbxflow: 21 stars, 2 contributors, MPL-2.0, created 2015-03-20, last commit 2024-09-18. 2D only; non-Newtonian (Bingham) flow, MRT, free surface; YAML-driven; depends on PyCall/PyPlot. Its own TODO still lists 3D and parallelisation as not done. Backed by a Computers & Fluids 2018 paper. — [grasingerm/lbxflow](https://github.com/grasingerm/lbxflow)
- UCL/LatBo.jl: 21 stars, last push 2017-02-24. Dead. — [UCL/LatBo.jl](https://github.com/UCL/LatBo.jl)
- Small/teaching/single-purpose repos (all 0-12 stars): Nappael/JuliaLatticeBoltzmann (D2Q9, 2021), henry2004y/LBM_tutorial (2020), willdickson/Swallowtail.jl (simplified LBM + immersed boundary, 2023), jonas-heinzmann/ElastoDynamicLBM.jl (2D elastodynamics, 2026-04), dinner-group/stave (active viscoelasticity, 2023), EricVaizman/LBM3D_BB ("3D, Julia, multi-GPU", 2025-08), DomowojS/JuLattice (2D, 2026-06), comp-physics/Carleman-QLBM (quantum LBM, 2026-04). — [GitHub search: lattice boltzmann, language Julia](https://github.com/search?q=lattice+boltzmann+language%3AJulia&type=repositories)
- ParallelStencil.jl (410 stars, BSD-3, last push 2026-12-09) is a stencil framework, not an LBM code; a code search of the repo for "lattice boltzmann" returned no files, so there is no LBM miniapp inside it. The LBM built on it is 0xBachmann's package above. — [omlins/ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl)

Community signal
- A Julia Discourse thread (started 2026-02-25, last reply 2026-03-18) from a user solving Navier-Stokes with LBM asked which GPU abstraction to use; the only existing Julia LBM mentioned by anyone was Trixi.jl's Taylor-Green elixir. No respondent pointed to a dedicated Julia LBM package. — [Julia Discourse](https://discourse.julialang.org/t/choosing-between-kernelabstractions-acceleratedkernels-parallelstencils-or-just-cuda-jl/135833)

### Inferences
- Verdict per project: Swalbe.jl = usable and maintained, but only for thin-film physics. Trixi.jl LBM = robust host framework, but LBM is a demonstrator (BGK only, no LBM-specific boundary conditions, multiphase or geometry handling visible in the examples) and its DG formulation will not reach stream-and-collide throughput. albers-btu = the most technically ambitious KernelAbstractions LBM found, but private-style research code (no README, no docs, no registration, one author, 3 months old, additive-manufacturing focus). OpenLUDWIG = feature-rich on paper, AGPL, script-style, single author, code drops rather than continuous development; its successor line appears to be the r-acad repos (same naming, same author group is an inference, not verified). LBMengine.jl, lbxflow, LatBo.jl, MarkRedeman = not candidates.
- Nothing found combines: registered package + docs + tests + general Navier-Stokes LBM + GPU portability + multiphase. That combination is absent in Julia.
- The requester can register under the name `LatticeBoltzmann` without a name clash in General, but two other unregistered repos use the same name (albers-btu, 0xBachmann), each with its own UUID.

### Gaps
- No project named "Lattice.jl" or "JuSwalbe.jl" was found as an LBM package on GitHub search or in General; JuSwalbe may be an earlier name of Swalbe.jl but this was not verified.
- JuliaHub / juliapackages.com listings and download statistics were not checked.
- Whether Trixi's LBM equations actually run on the new KernelAbstractions GPU path is not verified.
- Source code quality and correctness of albers-btu and OpenLUDWIG were not audited; feature claims are from file names and READMEs. OpenLUDWIG's root Project.toml could not be fetched.
- No independent user reports or citations were found for OpenLUDWIG, LBMengine.jl or albers-btu.

## Which Julia non-LBM CFD packages are relevant comparisons, and what design lessons do they offer?

### Takeaway
WaterLily.jl, Oceananigans.jl and Trixi.jl are the mature Julia CFD codes; all are active in December 2026, and WaterLily is the closest architectural template for an LBM package (Cartesian grid, KernelAbstractions, array-type-selected backend, differentiable, small code base).

### Cited Findings
- WaterLily.jl: 862 stars, 117 forks, 24 contributors, MIT (README badge), latest release v1.12.0 on 2026-11-26, last commit 2026-12-09. Incompressible 2D/3D Navier-Stokes on a Cartesian grid, geometric multigrid pressure solver, immersed boundaries defined by signed distance functions. — [WaterLily-jl/WaterLily.jl](https://github.com/WaterLily-jl/WaterLily.jl)
- WaterLily "uses KernelAbstractions.jl to multi-thread on CPU and run on GPU backends"; the backend is chosen by the array type passed in (`mem=CuArray`, `ROCArray` with AMDGPU, `MtlArray` with Metal, Float32 required on Apple GPUs). The 2025 Computer Physics Communications paper (doi 10.1016/j.cpc.2025.109748) is titled "WaterLily.jl: A differentiable and backend-agnostic Julia solver for incompressible viscous flow around dynamic bodies"; README cites costs "as low as 1.44 nano-seconds" (sentence truncated in my extraction, unit basis not confirmed). Has GPU CI on Buildkite. — [WaterLily.jl README](https://github.com/WaterLily-jl/WaterLily.jl)
- Oceananigans.jl: 1461 stars, 319 forks, MIT, latest release v0.119.0 on 2026-12-02, last push 2026-12-11. CPU/GPU by switching `CPU()` to `GPU()`. Differentiability is pursued through Enzyme.jl and Reactant.jl (Moses et al. 2026, "DJ4Earth", doi 10.1029/2025MS005615); GPU dynamical core paper Silvestri et al. 2025 (doi 10.1029/2024MS004465). — [CliMA/Oceananigans.jl](https://github.com/CliMA/Oceananigans.jl)
- Trixi.jl: forward-mode AD via ForwardDiff.jl, SciML ODE integration, threads + MPI, GPU via KernelAbstractions added incrementally from 2025-09. — [trixi-framework/Trixi.jl](https://github.com/trixi-framework/Trixi.jl)
- KernelAbstractions.jl itself: 539 stars, MIT, last push 2026-12-11. — [JuliaGPU/KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl)
- Practitioner benchmark from the Discourse thread (one user's code, A30 GPU): KernelAbstractions 15 ms vs CUDA.jl 16 ms per step, ParallelStencil initially 2x slower until thread-block settings were fixed, after which ParallelStencil and CUDA.jl both took about 17 s for the run; naive JACC.jl 83.7 s vs about 20 s. A maintainer (vchuravy) described ParallelStencil.jl and Chmy.jl as building on KernelAbstractions with domain-specific tools. — [Julia Discourse](https://discourse.julialang.org/t/choosing-between-kernelabstractions-acceleratedkernels-parallelstencils-or-just-cuda-jl/135833)

### Inferences
- Design lessons: (1) one kernel source via KernelAbstractions with the backend selected by array type gives CUDA/AMDGPU/Metal/CPU without a `cpu/` and `gpu/` code split (contrast LBMengine.jl, which duplicates its code tree). (2) Type-parametric precision (Float32 on Metal) must be designed in from the start. (3) Differentiability in the mature codes comes from generic Julia code plus ForwardDiff (WaterLily, Trixi) or Enzyme/Reactant (Oceananigans), not from a bespoke adjoint. (4) Geometry via signed distance functions (WaterLily) is a low-cost alternative to STL voxelisation for a first version. (5) All three have Documenter docs, CI, registration and papers; that packaging, not solver features, is what the Julia LBM codes lack.
- The Discourse numbers suggest KernelAbstractions carries no measurable overhead versus hand-written CUDA.jl for stencil kernels (single user report, not a controlled study).

### Gaps
- Oceananigans' use of KernelAbstractions was not confirmed from a source in this session (README extraction did not mention it).
- No source was found on Enzyme differentiating through KernelAbstractions GPU kernels in an LBM context.

## What is the status of the leading non-Julia LBM codes?

### Takeaway
The non-Julia field is active and well ahead: FluidX3D, OpenLB, waLBerla, XLB, Palabos (new GPU version) and Lettuce all had releases or commits in late 2025 to late 2026. Sailfish is dead; TCLB, HemeLB and taichi_LBM3D are slow or stalled.

### Cited Findings

| Code | Language / backend | Stars | Latest release | Last commit | Licence | Contributors (API) |
|---|---|---|---|---|---|---|
| FluidX3D | C++ / OpenCL | 5407 | v3.9, 2026-11-15 | 2026-12-09 | custom, non-commercial | 1 |
| XLB | Python / JAX, Warp, Neon | 527 | v0.3.2, 2026-11-20 | 2026-11-19 | Apache-2.0 | 9 |
| Lettuce | Python / PyTorch | 299 | 0.3.0, 2026-10-06 | 2026-10-06 | MIT | 7 |
| TCLB | C++/R templates / CUDA, HIP, MPI | 209 | v6.7, 2023-10-12 | 2025-11-27 (push 2026-03-12) | GPL-3.0 | 12 |
| Sailfish | Python / CUDA, OpenCL | 256 | none | 2019-11-06 (push 2022-02-03) | LGPL-3 | 10 |
| taichi_LBM3D | Python / Taichi | 395 | none | 2025-04-07 | MIT | 5 |
| waLBerla (GitHub mirror) | C++ + lbmpy codegen | 57 | tag v7.4 (date not verified) | 2026-12-10 | GPL-3.0 | n/a |
| HemeLB | C++ / MPI | 51 | tag version-1-3 | 2025-05-14 | LGPL-3.0 | 21 |
| Musubi (APES) | Fortran / MPI, octree | 8 | n/a | push 2026-10-16 | BSD-2-Clause | n/a |
| pylbm | Python | 170 | v0.12.0, 2026-11-09 | push 2026-11-09 | BSD-style (API: NOASSERTION) | n/a |

Sources for the table: [FluidX3D](https://github.com/ProjectPhysX/FluidX3D), [XLB](https://github.com/Autodesk/XLB), [Lettuce](https://github.com/lettucecfd/lettuce), [TCLB](https://github.com/CFD-GO/TCLB), [Sailfish](https://github.com/sailfish-team/sailfish), [taichi_LBM3D](https://github.com/yjhp1016/taichi_LBM3D), [waLBerla mirror](https://github.com/lssfau/walberla), [HemeLB](https://github.com/hemelb-codes/hemelb), [Musubi](https://github.com/apes-suite/musubi), [pylbm](https://github.com/pylbm/pylbm)

- FluidX3D licence (verbatim points): use granted "for public research, education or personal use"; "Commercial use is not allowed"; "Military use is not allowed"; "You may not train AI models on the source code of this software"; altered sources must be published if binaries or results from them are published. Copyright 2022-2026 Dr. Moritz Lehmann. — [FluidX3D LICENSE.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md)
- FluidX3D features: cross-vendor multi-GPU via domain decomposition on one machine, volume-of-fluid free surface, thermal LBM, moving mid-grid bounce-back boundaries, immersed-boundary particles, GPU voxelisation of binary STL, built-in OpenCL rasterisation and ray tracing. Newest version v3.9 (2026-11-15, "faster CPU FP16S"). — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- OpenLB: release 1.9 published December 2025 (Zenodo record dated 2025-12-18); adds preliminary AMD GPU support via HIP/ROCm and refactors almost all of its 138 examples into a new case style. In 2026 preliminary Intel GPU support through a new SYCL-based backend was added and tested on Aurora. — [OpenLB 1.9 news](https://www.openlb.net/news/openlb-release-1-9-available-for-download/); [Zenodo](https://zenodo.org/records/17899765); [OpenLB performance](https://www.openlb.net/performance/)
- Palabos: a redesigned multi-GPU version based on C++ standard parallel algorithms (hybrid CPU/GPU, object-oriented on CPU, data-oriented on GPU, no external libraries) is described in Latt & Coreixas, arXiv 2506.09242 (submitted 2025-06-10, revised 2026-01-09), with code at gitlab.com/unigespc/palabos; the Palabos site calls the GPU-capable version a "pre-release". Single-GPU performance is described as "similar to CUDA-native solvers". — [arXiv 2506.09242](https://arxiv.org/abs/2506.09242); [palabos.unige.ch](https://palabos.unige.ch/)
- waLBerla + lbmpy/pystencils: generated sparse LBM kernels reach up to 99% of maximal bandwidth utilisation on a single GPU and at least 82% scaling efficiency on up to 1024 NVIDIA A100 and up to 4096 AMD MI250X GPUs. ESPResSo 5.0 adopted waLBerla for its LB and electrokinetics on CPU and GPU. — [arXiv 2408.06880](https://arxiv.org/abs/2408.06880); [ESPResSo 5.0 release](https://www.icp.uni-stuttgart.de/news/news/Release-of-ESPResSo-5.0/)
- XLB (Autodesk): "fully differentiable 2D/3D" LBM library with JAX, NVIDIA Warp (single GPU) and Neon (multi-GPU dense, single-GPU multi-resolution) backends; nested-cuboid grid refinement; KBC collision; showcases at about 317 million cells (DrivAer) and about 400 million cells (building). — [XLB README](https://github.com/Autodesk/XLB)
- Lettuce: PyTorch-based 2D/3D LBM with automatic differentiation and neural-network integration, custom native CUDA kernel extensions, published on PyPI as `lettucecfd`, Python 3.12+. — [Lettuce README](https://github.com/lettucecfd/lettuce)
- TCLB: "MPI+CUDA, MPI+CPU or MPI+HIP"; models are written through a templating system (R, optionally Python/sympy). The repository tagline is "Templated MPI+CUDA/CPU Lattice Boltzmann code". — [TCLB README](https://github.com/CFD-GO/TCLB)
- taichi_LBM3D: 3D MRT solver with sparse storage for porous media; geometry imported as an ASCII 0/1 voxel file. — [taichi_LBM3D README](https://github.com/yjhp1016/taichi_LBM3D)
- STLBM: C++17 parallel-algorithms LBM from the Geneva group, the precursor of the Palabos GPU port (Latt, Coreixas, Beny, PLOS One 2021). — [STLBM page](https://www.unige.ch/hpfs/research/open-source-software/stlbm); [arXiv 2010.11751](https://arxiv.org/abs/2010.11751)
- M-Star: now sold by Siemens as "Simcenter M-Star", described as a GPU-native lattice Boltzmann solver for transient mixing and process flows. — [Siemens Simcenter M-Star](https://www.siemens.com/en-us/products/simcenter/fluids-thermal-simulation/m-star/); [mstarcfd.com](https://mstarcfd.com/software/)
- Other active open LBM codes seen in the star ranking: ludwig-cf/ludwig (C, 74 stars, pushed 2026-12-04), cfdemons/LUMA (C++, 59 stars, pushed 2025-07-02), lanl/MF-LBM (Fortran, 133 stars, pushed 2023-07-25), JAX-LaB (differentiable multiphase LBM for geosciences, arXiv 2506.17713). — [GitHub search](https://github.com/search?q=lattice+boltzmann&type=repositories&s=stars); [arXiv 2506.17713](https://arxiv.org/abs/2506.17713)

### Inferences
- Differentiable LBM is already served in Python (XLB, Lettuce, JAX-LaB) and by adjoint in TCLB (adjoint capability is from prior knowledge of TCLB; the README lines I extracted did not state it).
- FluidX3D's licence rules it out as a base for any commercial or defence-adjacent work and forbids deriving a port by training on its source; a Julia reimplementation of its published algorithms (esoteric pull, FP16 compression, which are in papers) is a separate matter from copying code. This is an inference, not legal advice.
- The FluidX3D contributor count of 1 is what the API returned; it probably reflects a single-maintainer commit model rather than zero outside input.
- Multiphase coverage among open codes: free-surface VOF (FluidX3D), phase-field and others via lbmpy/waLBerla, OpenLB, Palabos, TCLB. No Julia equivalent except albers-btu's unreleased Allen-Cahn/free-surface work.

### Gaps
- PowerFLOW (Dassault SIMULIA): no 2025-2026 version information was retrieved.
- M-Star: no version number or release date found.
- waLBerla v7.4 tag date, and current lbmpy/pystencils version numbers, not verified. The primary repository is on FAU GitLab, not GitHub.
- Palabos: no numbered release found for the GPU version; latest CPU release number not verified.
- Musubi, HemeLB (incl. GPU fork hemelb-gpu, last push 2021-10-08), Sailfish: feature details not re-verified this session.
- STLBM repository activity (GitLab) not checked.

## Performance benchmarks: MLUPS on CPU and GPU; Julia versus C++/OpenCL

### Takeaway
Top GPU codes report roughly 2,000 to 20,000 MLUPS per GPU depending on hardware and precision; no published, controlled Julia-versus-C++ LBM benchmark was found. The only Julia numbers are self-reported and several times lower, but for a heavier model.

### Cited Findings
- FluidX3D single-device (MLUPS, FP32/FP32 | FP32/FP16S | FP32/FP16C): RTX 4090 5624 | 11091 | 11496; RTX 5090 9522 | 18459 | 19141; A100 SXM4 80GB 10228 | 18448 | 11197; H100 SXM5 80GB 17602 | 29561 | 20227; Apple M2 Ultra GPU 4629 | 8769 | 7972; Apple M1 Ultra GPU 4519 | 8418 | 6915; CPU 2x EPYC 9754 3276 | 5077 | 5179; CPU 2x Xeon 6980P 7875 | 5112 | 5610 (CPU figures predate v3.9 CPU optimisations). Multi-GPU: 362344 MLUPS on 8x MI355X. — [FluidX3D README](https://github.com/ProjectPhysX/FluidX3D)
- OpenLB: about 1.33 trillion cell updates per second on up to 512 A100 GPUs (128 nodes, HoreKa, OpenLB 1.5, 2022); 21,120 billion cell updates per second on 1,000 nodes of Aurora with 4000 billion single-precision D3Q19 cells (2026); CPU: 142,479 MLUPS on 32,784 cores (Magnus, 2018). — [OpenLB performance](https://www.openlb.net/performance/)
- waLBerla on AMD MI250X: about 2100 MLUPS per GCD (a proxy app reached about 2250), 1500 MLUPS per GCD in a large-scale run. — [arXiv 2408.06880](https://arxiv.org/abs/2408.06880)
- STLBM: 3,700 MLUPS on an NVIDIA A100 in double precision at 200^3 or larger, memory-bandwidth limited. — [STLBM page](https://www.unige.ch/hpfs/research/open-source-software/stlbm)
- Palabos GPU port: 73-74% of theoretical memory-bandwidth peak on an A100 (NVIDIA developer blog). — [NVIDIA developer blog](https://developer.nvidia.com/blog/multi-gpu-programming-with-standard-parallel-c-part-2/)
- Older CUDA references: 650 MLUPS single precision on Tesla C2070; 682 MLUPS D3Q19 double precision on GTX Titan. — [arXiv 1112.0850](https://arxiv.org/abs/1112.0850); [arXiv 1703.08015](https://arxiv.org/abs/1703.08015)
- Julia, self-reported: OPEN_Ludwig on RTX 4090: 800+ MLUPS at 100^3, 600 at 200^3, 400 at 400^3, 300 at 600^3 (D3Q27, cumulant, refinement). — [OpenLUDWIG README](https://github.com/flt-acdesign/OpenLUDWIG)
- Julia, self-reported: 0xBachmann LatticeBoltzmann.jl about 292 GB/s effective memory throughput on a P100 against an advertised peak near 550 GB/s. — [0xBachmann docs](https://0xbachmann.github.io/LatticeBoltzmann.jl)
- Julia abstraction overhead (single user, A30): KernelAbstractions 15 ms vs CUDA.jl 16 ms. — [Julia Discourse](https://discourse.julialang.org/t/choosing-between-kernelabstractions-acceleratedkernels-parallelstencils-or-just-cuda-jl/135833)

### Inferences
- Per-GPU arithmetic from the OpenLB figures: 1.33e12 / 512 is about 2,600 MLUPS per A100; 21,120e9 / 1,000 nodes is about 21,100 MLUPS per Aurora node (Aurora has 6 GPUs per node from prior knowledge, giving about 3,500 MLUPS per GPU; the GPU count is not from the cited page).
- CPU per-core: 142,479 / 32,784 is about 4.3 MLUPS per core (2018 hardware).
- On the same RTX 4090, OPEN_Ludwig's 300-800 MLUPS is 7x to 19x below FluidX3D's 5624 MLUPS (FP32). The comparison is not like for like: D3Q27 cumulant with refinement and LES versus FluidX3D's D3Q19 SRT benchmark. It still shows no Julia code has demonstrated bandwidth-limited throughput publicly.
- LBM is memory-bandwidth bound, so a well-written Julia kernel (single population array, in-place streaming, Float32) should in principle land near C++/OpenCL; the Discourse data point supports "no abstraction penalty", but nobody has published that for LBM.

### Gaps
- No paper or post giving a controlled Julia LBM versus C++/CUDA/OpenCL MLUPS comparison was found.
- No MLUPS figures retrieved for XLB (Warp/Neon), Lettuce, TCLB, Palabos GPU (only percentage of bandwidth), or albers-btu.
- The remaining 35k characters of the FluidX3D README (rest of multi-GPU table) were not read; a higher multi-GPU record may exist.

## Is there a gap in the Julia ecosystem, or a project good enough to adopt?

### Takeaway
There is a clear gap: no registered, documented, backend-portable, general-purpose Julia LBM package exists. No existing project is a safe adoption target; the realistic options are a rewrite on KernelAbstractions, optionally reaching out to the one technically similar author.

### Cited Findings
- General contains no lattice Boltzmann fluid package other than Swalbe (thin film). — [General registry](https://github.com/JuliaRegistries/General)
- The only KernelAbstractions-based Julia LBMs are albers-btu/LatticeBoltzmann.jl (0 stars, 1 author, no README content, last commit 2026-10-19) and OpenLUDWIG (AGPL-3.0, 1 author, last commit 2026-02-09). — [albers-btu](https://github.com/albers-btu/LatticeBoltzmann.jl); [OpenLUDWIG](https://github.com/flt-acdesign/OpenLUDWIG)
- A Julia user doing LBM in February-March 2026 was writing their own GPU code and wanted CPU + Metal + NVIDIA portability, and was pointed to generic frameworks, not to an LBM package. — [Julia Discourse](https://discourse.julialang.org/t/choosing-between-kernelabstractions-acceleratedkernels-parallelstencils-or-just-cuda-jl/135833)
- The dominant open code, FluidX3D, forbids commercial and military use. — [FluidX3D LICENSE.md](https://github.com/ProjectPhysX/FluidX3D/blob/master/LICENSE.md)
- Differentiable LBM exists in Python (XLB Apache-2.0, Lettuce MIT). — [XLB](https://github.com/Autodesk/XLB); [Lettuce](https://github.com/lettucecfd/lettuce)

### Inferences
- Adopt-versus-rewrite assessment:
  - Swalbe.jl: wrong physics scope; contribute only if thin films are the goal.
  - Trixi.jl: contributing collision models there is possible and benefits from 60 contributors, but the DG formulation is a different method from standard LBM, with different cost and boundary-condition machinery.
  - albers-btu: closest in architecture (KA, CUDA, esoteric pull, TRT/KBC, free surface, thermal, Allen-Cahn) and MIT-licensed, so code could legally be reused or the author approached; risk is bus factor 1, no docs, DEV version, application-specific coupling (laser, powder).
  - OpenLUDWIG / r-acad: AGPL-3.0 makes it unattractive as a base for an MIT package; useful as a reference for cumulant + refinement + Bouzidi in Julia.
- Features a new package could offer that no Julia project offers together: registered and documented; one KernelAbstractions kernel set for CPU threads, CUDA, AMDGPU, Metal; D2Q9/D3Q19/D3Q27 with BGK/TRT/MRT or cumulant; standard boundary conditions (bounce-back, Zou-He, interpolated); geometry from SDF or STL; at least one multiphase model; published MLUPS against FluidX3D on the same hardware; a permissive licence (the niche FluidX3D leaves open); AD compatibility (the niche XLB and Lettuce fill in Python).
- A credible MLUPS benchmark would itself be a contribution, since none is published for Julia.
- Main risk of a rewrite: single-maintainer abandonment, which is the failure mode of nearly every Julia LBM repo listed above (and of the requester's own earlier package).

### Gaps
- Demand size is unknown: no download statistics, issue traffic, or user counts for Julia LBM were gathered.
- Whether the albers-btu author intends to release or register the package is unknown.
- MPI/multi-GPU feasibility in Julia for LBM (ImplicitGlobalGrid, MPI.jl with KernelAbstractions) was not researched beyond the 0xBachmann example.
