# CAD geometry pipeline: build123d → Julia LBM (state as of 2026-12-11)

Conventions used in these notes:

- "Local registry" = the Julia General registry copy on the developer machine (`~/.julia/registries/General.tar.gz`, last updated 2026-12-06), read directly during this research. Upstream: [JuliaRegistries/General](https://github.com/JuliaRegistries/General). Versions quoted from it are "latest registered as of 2026-12-06".
- Items marked **[memory]** are background knowledge that was *not* re-fetched in this session; treat as unverified until checked.
- Developer machine observed: macOS (Darwin 27), Apple Silicon, `julia 1.12.5` via juliaup (1.13.4 is the current release channel), `python3` from Homebrew, `uv` installed.
- Several doc pages could not be fetched (build123d `import_export.html` returned 404 on both `latest` and `stable`; gmsh.info and gitlab.onelab.info timed out). build123d export facts therefore come from the library *source* on the `dev` branch, which is stronger than docs for signatures but may be ahead of the 0.14.0 release.

---

## 1. build123d: version/status, export formats, labels/colors, meshing

### Takeaway
build123d is actively released (0.14.0 on 2026-12-04, OCP 8.0.x, Python 3.11–3.14) and exports STEP, BREP, STL, glTF, OBJ and 3MF. Names and colors are carried in STEP/glTF/3MF only at the *shape (solid/assembly-node)* level; there is no per-face name export, so inlet/outlet/wall tagging must be done by exporting boundary regions as separate labelled shapes/files or by a sidecar file.

### Cited Findings
- Latest release is **0.14.0, uploaded 2026-12-04**; `requires_python >=3.11,<3.15`; depends on `cadquery-ocp-novtk >=8.0,<8.1`, `lib3mf>=2.4.1` (or `py-lib3mf` on linux-aarch64), `ocpsvg >=0.7,<0.8`, `numpy >=2,<3`, plus `ezdxf`, `scipy`, `anytree`, `bd_materials`, etc. `trimesh` is not a dependency. — [PyPI JSON](https://pypi.org/pypi/build123d/json)
- Release cadence: 0.9.0 (2025-02-04), 0.9.1 (2025-02-14), 0.10.0 (2025-11-05), 0.11.0 (2026-06-17), 0.11.1 (2026-07-02), 0.12.0 (2026-09-18), 0.13.0 (2026-09-21), 0.14.0 (2026-12-04). — [PyPI JSON](https://pypi.org/pypi/build123d/json)
- 0.11.0 switched from `cadquery-ocp` to `cadquery-ocp-novtk` 7.9 (VTK no longer a dependency), added Python 3.14, added file-object (BytesIO) export for STL/STEP/SVG/DXF/3MF and STL import rescaling, and disabled automatic OCCT naming in glTF where it overwrote user labels. — [build123d releases](https://github.com/gumyr/build123d/releases)
- 0.12.0 added `export_obj()`, materials (`Shape.material`, `bd_materials`), glTF material/UV export, and `Shape.tessellate_with_uvs()`; removed long-deprecated APIs; `Unit` became a `StrEnum`; `add()` renamed `insert()`. 0.13.0 is the same as 0.12.0 but on OCP 8.0.1.0.0. — [build123d releases](https://github.com/gumyr/build123d/releases)
- 0.14.0: sheet-metal modelling (`BuildSheet`), dropped `scikit-learn`/`sympy` (import time roughly halved), `import_step` returns shapes without a wrapping `Compound` and keeps label punctuation except `/`, exporting an empty shape raises `ValueError`, empty results are empty objects instead of `None`, `Solid(shell)` raises for an unclosed shell. — [build123d releases](https://github.com/gumyr/build123d/releases)
- The 0.14.0 release page was summarised as saying v0.15.0 will replace the `OCP` binding with "nanocct". A follow-up search found no corroboration. **Single-source, unverified — check before relying on OCP-level code.** — [build123d releases](https://github.com/gumyr/build123d/releases)
- The project roadmap targets a stable API for 1.0.0. — [build123d Roadmap (wiki mirror)](https://scour.ing/p/https://github.com/gumyr/build123d/wiki/Roadmap)
- Export signatures on the `dev` branch — [exporters3d.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/exporters3d.py):
  - `export_step(to_export, file_path, unit=Unit.MM, write_pcurves=True, precision_mode=PrecisionMode.AVERAGE, *, timestamp=None)`
  - `export_stl(to_export, file_path, tolerance=1e-3, angular_tolerance=0.1, ascii_format=False)`
  - `export_brep(to_export, file_path, binary=False, version=None, triangulation=True)`
  - `export_gltf(to_export, file_path, unit=Unit.MM, binary=False, linear_deflection=0.001, angular_deflection=0.1)`
  - `export_obj(to_export, file_path, linear_deflection=0.001, angular_deflection=0.1, include_uvs=True, atlas_packing=True, atlas_gutter=0.0)`
- `tolerance` / `linear_deflection` is the maximum distance between a curve and its tessellation; `angular_tolerance` / `angular_deflection` limits the angle between segments. `export_stl`, `export_brep`, `export_obj` take **no unit argument**; `export_step`/`export_gltf` do. glTF export temporarily rotates −90° about X (Z-up → Y-up). — [exporters3d.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/exporters3d.py)
- STEP/glTF go through an XCAF document: one preorder traversal adds the root (`AddShape`) and children (`AddComponent`); names are written as `TDataStd_Name`; node colors as `XCAFDoc_ColorGen`. STEP writer has color, layer and name modes enabled. `export_step` uses auto-naming: an unlabeled node inherits the nearest labelled ancestor's name with a numeric suffix ("box-0", "box-1"). — [exporters3d.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/exporters3d.py)
- Sub-shape attributes are limited: only leaf `Compound` wrappers get sub-shape **colors** (`Part` → its solids, `Sketch` → its faces, `Curve` → its edges). There is no code path writing per-face names of a solid. — [exporters3d.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/exporters3d.py)
- `Mesher(unit=Unit.MM)` (lib3mf-based): `add_shape(shape, linear_deflection=0.001, angular_deflection=0.1, mesh_type=MeshType.MODEL, part_number=None, uuid_value=None)`; accepts one shape or an iterable, flattens compounds, one 3MF mesh object per shape; `write()` accepts `.3mf` or `.stl`; `read()` returns shapes with label (from mesh name) and object-level color restored. — [mesher.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/mesher.py)
- `Mesher` triangulates with `BRepMesh_IncrementalMesh` (relative deflection, parallel), **merges vertices** after rounding, drops degenerate triangles, raises `RuntimeError` for an invalid mesh and warns "3mf mesh is not manifold" when `IsManifoldAndOriented()` fails. Shape label → 3MF mesh name; shape color → base-material display color. — [mesher.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/mesher.py)

### Inferences
- Because face-level names are not exported, the robust way to carry boundary semantics out of build123d is one of: (a) build the boundary patches as separate labelled `Face`/`Compound` children and export one file (or one 3MF object) per region, (b) select faces in Python (`solid.faces()` + selectors) and write per-region triangle arrays plus a JSON sidecar (`{"inlet": {plane origin, normal, bbox}, ...}`), or (c) export only the solid and re-identify inlet/outlet in Julia by geometric predicates (planar face on the domain bounding box, normal direction, centroid). Option (b)/(c) are independent of STEP-reader behaviour and thus the most robust.
- `Mesher` is the better mesh route than `export_stl` for LBM: it produces indexed, vertex-merged meshes and tells you at export time whether the result is manifold and oriented, which is exactly the precondition for parity/flood-fill/pseudonormal signing downstream.
- The default deflection 1e-3 is in model units (mm by default; the source does not state units). For LBM the tessellation error should be well under the lattice spacing Δx (e.g. ≤ 0.05–0.1 Δx) so that link-wise distances q are not dominated by faceting; set `linear_deflection` from Δx rather than leaving the default.
- STL carries no units and build123d's STL export has no unit argument, so the Julia side must own the mm → lattice-unit scaling explicitly.
- **[memory]** `Shape.tessellate(tolerance, angular_tolerance)` returns vertices and triangle indices directly in Python, which avoids files entirely when driven via PythonCall (the 0.12.0 release notes' "new `tessellate_with_uvs`" implies the plain `tessellate` exists).

### Gaps
- The official import/export documentation page could not be fetched (404), so the format table as documented for 0.14.0 was not verified; signatures are from the `dev` branch source.
- No evidence found of an official gmsh integration inside build123d; the "External Tools" docs page 404'd. Whether a maintained build123d→gmsh helper exists in late 2026 is unknown.
- Whether `cadquery-ocp-novtk 8.0.x` ships macOS arm64 wheels for every supported Python was not checked on PyPI (expected, but unverified).
- The "nanocct replaces OCP in 0.15" claim is unverified (see above).

---

## 2. Reading the geometry in Julia

### Takeaway
There is no registered Julia wrapper for OpenCascade and no 3MF/STEP reader in MeshIO; the practical options are (1) STL/OBJ/PLY through FileIO + MeshIO → GeometryBasics, (2) STEP through Gmsh.jl, whose JLL binary links OCCT, and (3) driving build123d in-process with PythonCall/CondaPkg. Option (1) is the lowest-risk default, (3) is the best for parametric loops and per-face tagging, (2) is the only pure-Julia-side way to consume STEP with CAD face identity.

### Cited Findings
- Latest registered versions (2026-12-06): MeshIO 0.5.5, GeometryBasics 0.5.13, FileIO 1.20.0, Meshes 0.60.17, Gmsh 0.3.1, gmsh_jll 4.15.4+0, OCCT_jll 7.9.3+0, PythonCall 0.9.37, CondaPkg 0.2.38, ImplicitBVH 0.7.1, WaterLily 1.12.0, WaterLilyMeshBodies 0.2.0, WaterLilyNarrowBand 0.1.1, ParametricBodies 0.3.4, WriteVTK 1.22.0, Makie 0.24.17, Metal 1.13.0, Enzyme 0.13.221, Meshing 0.7.1, MarchingCubes 0.1.11, CxxWrap 0.17.5. — local registry ([JuliaRegistries/General](https://github.com/JuliaRegistries/General))
- MeshIO loads `obj`, `stl`, `ply`, `off`, `msh`, `2DM`; 3MF and glTF are not listed. — [MeshIO.jl README](https://github.com/JuliaIO/MeshIO.jl)
- `OCCT_jll` exists (versions 7.6.2, 7.7.2, 7.9.2, 7.9.3), but the only registered package that depends on it is `gmsh_jll`; i.e. **no registered Julia OpenCascade wrapper**. — local registry ([JuliaRegistries/General](https://github.com/JuliaRegistries/General))
- Gmsh.jl (0.2+) depends only on `gmsh_jll`, i.e. the binary is delivered as a Julia artifact. — local registry ([JuliaRegistries/General](https://github.com/JuliaRegistries/General)); Gmsh.jl is "the Julia API for Gmsh" — [Gmsh.jl](https://github.com/gpeairs/Gmsh.jl)
- Gmsh's official `step_assembly.py` demo reads STEP labels with `getEntityName` after import, splits the label path on "/", and creates physical groups per component with `addPhysicalGroup`/`setPhysicalName`. — [step_assembly.py (Debian mirror, gmsh 4.15.1)](https://sources.debian.org/src/gmsh/4.15.1%2Bds1-2/examples/api/step_assembly.py)
- Label import must be enabled before `importShapes`; sources disagree on the option namespace (`Geometry.OCCImportLabels` pattern in a GitLab issue vs. `Mesh.OCCImportLabels` in a 2020 mailing-list reply). — [gmsh issue 559](https://gitlab.onelab.info/gmsh/gmsh/-/issues/559); [gmsh list 2020](https://onelab.info/pipermail/gmsh/2020/013693.html)
- In 2019 a gmsh maintainer suspected OpenCASCADE only handled *volume* labels (surface labels/colors not appearing); a 2020 thread says label and color reading is supported; colors are read analogously to names. Later issues about STEP entity/body names exist (#2437, #2546). — [gmsh list 2019 "STEP Labels"](https://onelab.info/pipermail/gmsh/2019/013040.html); [gmsh list 2020](https://onelab.info/pipermail/gmsh/2020/013986.html); [gmsh list 2019 colors](https://onelab.info/pipermail/gmsh/2019/013441.html); [issue 2437](https://gitlab.onelab.info/gmsh/gmsh/-/issues/2437)
- Meshes.jl provides `sideof(point, mesh)` (IN/OUT, citing Jacobson et al. 2013 generalized winding numbers) and `winding(points, object)` returning a continuous generalized winding number. — [Meshes.jl sideof](https://juliageometry.github.io/MeshesDocs/dev/algorithms/sideof); [Meshes.jl winding](https://juliageometry.github.io/MeshesDocs/dev/algorithms/winding)
- WaterLilyMeshBodies accepts an STL path, a `GeometryBasics.Mesh`, or a `Ferrite.Grid`, and triangulates non-triangular faces. Its registered deps include FileIO, MeshIO, GeometryBasics, ImplicitBVH, WriteVTK. — [WaterLilyMeshBodies.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl); local registry
- Registry names that look relevant but were **not inspected** (leads only): `GLTF`, `CGAL`, `libigl_jll`, `IGLWrap_jll`, `PointInPoly`, `VoxelModel`, `VoxelShapes`, `FinEtoolsVoxelMesher`, `ConstructiveGeometry`, `ImplicitGeometries`, `DistanceFields`, `SignedDistanceField`, `SignedDistanceFunction`, `PolySignedDistance`. — local registry ([JuliaRegistries/General](https://github.com/JuliaRegistries/General))

### Inferences
Pros/cons matrix (synthesis of the above):

| Route | Pros | Cons |
|---|---|---|
| STL (binary) → `FileIO.load` → `GeometryBasics.Mesh` | Trivial, pure Julia, works with ImplicitBVH/WaterLilyMeshBodies/Makie directly | No units, no names, one region per file; STL is a triangle soup (**[memory]** vertices are not shared, so adjacency/pseudonormals need a dedup/weld pass); quality fixed at export time |
| OBJ/PLY → MeshIO | Indexed vertices; `export_obj` exists since build123d 0.12 | Still no region semantics unless one file per region |
| 3MF | Best mesh container from build123d (`Mesher`: welded, manifold-checked, names, colors, units, multi-object) | No Julia reader found; would need a small ZIP+XML reader (3MF is a zipped XML model) or PythonCall |
| STEP → Gmsh.jl (OCC kernel in `gmsh_jll`) | Exact B-rep; every CAD face becomes a surface entity, so triangles come with a face tag → natural inlet/outlet/wall tagging; re-mesh at any resolution from Julia; no Python at runtime | Global-state C API; STEP face names unreliable (volume labels more reliable); another mesher's tolerances; heavier dependency |
| PythonCall + CondaPkg → build123d in-process | Single source of truth, parametric loop without files, per-face selection with build123d selectors, direct `tessellate` arrays | Python env management (CondaPkg/pip), GIL/threading care, OCP import time, version churn (0.x API, possible kernel-binding change) |
| Direct OCCT from Julia | Would be ideal | Not available: `OCCT_jll` has no wrapper; writing one with CxxWrap is a large project |

- For this project, the lowest-friction region tagging is: one mesh per boundary region *from the same tessellation* (tessellate the solid once, then split triangles by owning face), so that region meshes share edges exactly and their union stays watertight.
- With Gmsh.jl, region identification that does not depend on names is possible: classify surface entities by bounding box / centroid / normal (**[memory]** `gmsh.model.getBoundingBox`, `gmsh.model.occ.getCenterOfMass`, `gmsh.model.getNormal`), then emit per-triangle region IDs from the 2D mesh of each surface.
- **[memory]** PythonCall setup: declare `build123d` under `[pip.deps]` in `CondaPkg.toml`; the user's project rule forbids agent-run `Pkg.add`, so package additions (PythonCall, CondaPkg, MeshIO, ImplicitBVH, Gmsh, WriteVTK…) must be requested from the human.

### Gaps
- No evidence of a Julia 3MF reader or STEP reader other than via gmsh; not exhaustively searched (JuliaHub full-text search not done).
- Whether `gmsh_jll 4.15.4` on aarch64-apple-darwin is built with OCC enabled was not tested on the machine (it depends on `OCCT_jll` in the registry, which strongly suggests yes).
- Current (4.15.x) correct option name for STEP label import and whether face-level names written by any exporter survive was not verified (gmsh.info timed out).
- MeshIO STL details (ASCII vs binary, dedup behaviour) are not stated in the README.

---

## 3. Voxelization and SDF algorithms; Julia implementations; how other LBM codes do it

### Takeaway
Production LBM codes use three families: axis-aligned ray casting with parity (FluidX3D, OpenLB, XLB "ray"), conservative triangle–box overlap for surface cells (XLB "AABB"), and tree-accelerated closest-triangle signed distance (waLBerla distance octree, WaterLilyMeshBodies BVH). In Julia, the only maintained, GPU-capable building block found is ImplicitBVH.jl (used by WaterLilyMeshBodies.jl); there is no ready-made "mesh → SDF on a lattice with link distances" package, so a small in-house voxelizer is justified.

### Cited Findings
**FluidX3D**
- v2.1 replaced per-voxel ray casting (runtime N³×triangles) with rays cast only from the 2D bottom layer of grid points, classifying each column from sorted crossing distances (runtime N²×triangles), reported ~500× faster (minutes → milliseconds); limited to the mesh bounding box; ray direction chosen along the axis with the smallest bounding-box cross-section. Multi-GPU binary-identical results were an issue fixed in v2.16. — [FluidX3D v2.1 release notes](https://github.com/ProjectPhysX/FluidX3D/releases/tag/v2.1)
- Host API: `voxelize_mesh_on_device(const Mesh* mesh, uchar flag, const float3& rotation_center, const float3& linear_velocity, const float3& rotational_velocity)` and `voxelize_stl(path, center, rotation, size, flag)`; for rotating meshes the ray axis closest to the rotation axis is chosen; bounding box padded by 2 cells "for re-voxelization of moving objects"; re-voxelization is the caller's responsibility; `unvoxelize_mesh_on_device` exists. — [FluidX3D lbm.cpp](https://raw.githubusercontent.com/ProjectPhysX/FluidX3D/master/src/lbm.cpp)
- Kernel details: one axis-aligned ray per column; Möller–Trumbore bidirectional ray–triangle test against *all* triangles (no BVH); distances stored in `ushort distances[64]` ("allow up to 64 mesh intersections"), insertion-sorted; inside/outside by parity with **error correction** using a second, backward ray count ("cast a second ray to check if starting point is really inside"); a point is outside if no intersections remain ahead. For moving bodies each solid cell stores `u = u_lin + cross(center − p, ω)` and DDFs are re-initialised from equilibrium with ρ=1 "to prevent mass drift". — [FluidX3D kernel.cpp](https://raw.githubusercontent.com/ProjectPhysX/FluidX3D/master/src/kernel.cpp)

**OpenLB**
- `STLreader(fName, voxelSize, stlSize=1, int method=2, bool verbose=false, T overlap=0., T max=0.)`. An octree is built from the voxel size; triangle/octree-node intersections are stored per node; a node is a leaf if its radius equals voxelSize or it contains no triangles. — [OpenLB STLreader doxygen](https://www.openlb.net/DoxyGen/html/d2/d60/classolb_1_1STLreader.html); [OpenLB User Guide 1.6](https://arxiv.org/pdf/2307.11752)
- One indicate method casts a ray for each of x, y, z and takes a majority vote of the three; an older variant is "slower, more stable"; maintainers suggest switching method (1 or 3) if the octree is wrong; artifacts were traced to a non-watertight STL, and inlets/outlets should be closed. — [OpenLB forum: STL voxelization](https://www.openlb.net/forum/topic/stl-voxelization/); [reply](https://www.openlb.net/forum/reply/4586/)
- `STLreader::distance` "computes distance to closest triangle intersection" (ray-based distance along a direction, which is what Bouzidi-type boundaries need). — [OpenLB STLreader doxygen](https://www.openlb.net/DoxyGen/html/d2/d60/classolb_1_1STLreader.html)

**waLBerla**
- `mesh_common` wraps OpenMesh and provides a distance octree; `TriangleDistance` (DistanceComputations.h) "adds the necessary information to the mesh's triangles and offers functions to compute a signed point↔triangle distance" (`sqSignedDistance`, …); `DistanceOctree` reduces evaluations from O(n) to O(log n) (7.2 defaults: `maxDepth=20`, `minNumTriangles=25`); a `ContainmentOctree` gives faster pure inside/outside tests; helpers like `createStructuredBlockStorageInsideMesh` take a DistanceOctree and dx. — [waLBerla DistanceOctree](https://www.walberla.net/doxygen/classwalberla_1_1mesh_1_1DistanceOctree.html); [TriangleDistance](https://www.walberla.net/doxygen/classwalberla_1_1mesh_1_1TriangleDistance.html); [mesh module](https://www.walberla.net/doxygen/group__mesh.html); [waLBerla paper](https://arxiv.org/pdf/1909.13772)
- The sign method for mesh SDFs via angle-weighted pseudonormals is Bærentzen & Aanæs (2005). That waLBerla uses exactly this variant was not confirmed. — [Bærentzen & Aanæs](https://backend.orbit.dtu.dk/ws/portalfiles/portal/3977815/B_rentzen.pdf)

**Palabos**
- Workflow: `TriangleSet` → `DEFscaledMesh` → `TriangleBoundary3D` → `VoxelizedDomain3D`. Palabos analyses mesh topology, so the STL **must be manifold**; non-manifold/faulty STLs trigger assertions in `createEdgeTable` or `bad_alloc` during hole detection. With the Guo off-lattice boundary, a developer states the STL resolution does not limit accuracy. Some BCs legitimately leave flow inside the solid. — [Palabos forum: STL file voxelization](https://palabos-forum.unige.ch/t/stl-file-voxelization/2952); [Palabos forum: STL construction](https://palabos-forum.unige.ch/t/stl-construction/1439)

**XLB (Autodesk, Warp/Neon backends)**
- Four mesh voxelization methods are defined: `AABB` (1), `RAY` (2), `AABB_CLOSE` (3, option `close_voxels`), `WINDING` (4). — [XLB mesh_voxelization_method.py](https://raw.githubusercontent.com/Autodesk/XLB/main/xlb/operator/boundary_masker/mesh_voxelization_method.py)
- Base class: builds a `wp.Mesh` (Warp BVH); mesh must be fully inside the domain; `mesh_voxel_intersect` does `wp.mesh_query_aabb` over the unit cell then an exact triangle–box test (plane-side check + per-axis edge tests, i.e. the Akenine-Möller/SAT style test), "assumes mesh has valid normals"; mesh maskers are Warp/Neon only (JAX raises `NotImplementedError`), 3D only. — [XLB mesh_boundary_masker.py](https://raw.githubusercontent.com/Autodesk/XLB/main/xlb/operator/boundary_masker/mesh_boundary_masker.py)
- Ray masker: from each cell centre a ray is cast along every lattice direction with max length = link length ("diagonals are longer") using `wp.mesh_query_ray`; a hit marks the cell as boundary, sets `missing_mask` at the opposite index, and (when `needs_mesh_distance`) stores hit-distance / link-length ∈ [0,1] in `distances[dir, cell]` — i.e. the Bouzidi q is produced *during* voxelization, with no inside/outside parity test at all. — [XLB ray.py](https://raw.githubusercontent.com/Autodesk/XLB/main/xlb/operator/boundary_masker/ray.py)
- Warp exposes `mesh_query_point_sign_winding_number` (closest point with winding-number sign), which is the primitive behind winding-based signing. — [Warp docs](https://nvidia.github.io/warp/stable/language_reference/_generated/warp.mesh_query_point_sign_winding_number.html)
- XLB documents an interpolated bounce-back BC "for representing curved boundaries" (Bouzidi). — [XLB boundary conditions](https://autodesk.github.io/XLB/boundary_conditions)

**Other GPU voxelization literature**
- Janßen, Koliha & Rung: rigorously parallel GPU *surface* voxelization that tests grid nodes within each triangle's AABB for distance and relative angles. — [CiCP article](https://global-sci.com/cicp/article/view/7565)
- Jaber, Essel & Sullivan (arXiv Dec 2025): GPU-native embedding of stationary triangle meshes into forest-of-octrees grids, building a flattened lookup table of cut-link distances for interpolated bounce-back. — [arXiv 2512.01251](https://arxiv.org/html/2512.01251v1)
- Barill et al. (SIGGRAPH 2018) fast winding numbers target soups and clouds, with voxelization and signing distance fields among the applications. — [Barill et al. 2018 PDF](https://www.dgp.toronto.edu/projects/fast-winding-numbers/fast-winding-numbers-for-soups-and-clouds-siggraph-2018-barill-et-al.pdf)

**Julia packages**
- ImplicitBVH.jl (0.7.1): implicit BVH from bounding volumes (BSphere/BBox), Morton-code ordering, `traverse` (contacts), `traverse_rays(bvh, points, directions)`, multithreaded CPU and GPU via CUDA.jl/AMDGPU.jl/oneAPI.jl/**Metal.jl** arrays (KernelAbstractions/AcceleratedKernels). Benchmarks on a Mac M3 Max (249,882-triangle dragon): BVH build 7.11 ms (1 thread) / 2.63 ms (4 threads); 100,000 rays 369.7 ms / 113.8 ms; the ray traversal returns ray↔bounding-volume candidates, not exact triangle hits. — [ImplicitBVH.jl](https://github.com/StellaOrg/ImplicitBVH.jl); deps from local registry
- WaterLilyMeshBodies.jl (0.2.0, registered; versions 0.1.0–0.2.0): `MeshBody(path_or_mesh; scale=1f0, map=(x,t)->x, boundary=false, half_thk=1.866f0, mem=Array, primitive=BBox)`; closest-triangle queries through an ImplicitBVH BVH in O(log N); with `boundary=true` the distance is signed (negative inside) and **the sign is determined by flood-fill**, requiring a watertight mesh with outward normals; with `boundary=false` the body is a shell of finite thickness; works on CPU and GPU (`mem=CUDA.CuArray`); `update!(body, new_mesh, dt)` and `MotionInterpolation` for moving meshes; `NarrowBand(MeshBody(...), dims)` re-measures only near the surface; `SurfaceForces` integrates per-triangle forces. — [WaterLilyMeshBodies.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl); local registry
- History: the mesh-body work began as WaterLily PR #267 (opened 2025-12-17), was closed unmerged on 2026-03-30 and "moved to" WaterLilyMeshBodies.jl; discussion notes ~100× faster measure with the BVH on the dragon, that a correct signed distance needs to start from `floatmax` and find the true closest triangle, and that the stackless traversal is a limitation. — [WaterLily PR #267](https://github.com/WaterLily-jl/WaterLily.jl/pull/267)
- Only three registered packages depend on ImplicitBVH: WaterLilyMeshBodies, NeumannKelvin, AsteroidShapeModels. — local registry
- Meshes.jl has `sideof(point, mesh)` and `winding` (generalized winding number, Jacobson 2013); complexity not documented. — [Meshes.jl sideof](https://juliageometry.github.io/MeshesDocs/dev/algorithms/sideof); [winding](https://juliageometry.github.io/MeshesDocs/dev/algorithms/winding)
- DistMesh.jl is SDF → mesh (the reverse direction); its docs point to Interpolations.jl and AdaptiveDistanceFields.jl for turning gridded/level-set data into an approximate SDF. — [DistMesh.jl docs](https://docs.juliahub.com/General/DistMesh/stable/)
- Registered but stale-looking by version number: SignedDistanceFields 0.4.1, AdaptiveDistanceFields 0.1.0, Descartes 0.1.0, DistMesh 0.2.0, RegionTrees 0.3.4, EnhancedGJK 0.4.2, DistanceTransforms 0.3.0. — local registry
- WhatsThePoint.jl documents a point-in-volume test with an octree (`isinside`). — [WhatsThePoint.jl docs](https://juliameshless.github.io/WhatsThePoint.jl/dev/isinside_octree)
- ParametricBodies.jl (0.3.4) is the WaterLily companion for parametric-curve bodies. — [ANN ParametricBodies.jl](https://discourse.julialang.org/t/ann-parametricbodies-jl/117791); local registry

### Inferences
- Algorithm choice for a Cartesian LBM lattice (N³ cells, T triangles):
  - **Column ray casting + parity** (FluidX3D style) is O(N²·T) brute force or O(N²·log T) with a BVH/2D triangle binning, embarrassingly parallel, and gives exact inside/outside for watertight meshes. It is the simplest thing to write in Julia and port to KernelAbstractions. Add the FluidX3D-style second-ray consistency check or a 3-axis majority vote (OpenLB) for robustness.
  - **Link-wise ray casting** (XLB "RAY") gives q for every cut link directly and does not need a sign at all, but by itself cannot fill the solid interior; combine with column parity or flood-fill for the solid mask.
  - **Triangle–box overlap** (XLB "AABB") is the conservative choice for thin features: any cell touched by a triangle becomes boundary, so nothing leaks, at the cost of thickening by up to one cell.
  - **Closest-triangle SDF via BVH** (waLBerla, WaterLilyMeshBodies) is needed when a true distance field is wanted (narrow-band SDF for q via interpolation, wall functions, BDIM/IBM kernels, smooth porosity). Sign options: angle-weighted pseudonormal (needs welded, consistently oriented manifold mesh), flood-fill from a known outside seed (needs watertightness at lattice resolution only), or generalized winding number (tolerates soups/holes; costlier).
- A practical hybrid: compute unsigned distance only in a narrow band (cells whose AABB-expanded neighbourhood touches a triangle), obtain the sign from column parity or flood-fill, and optionally extend with a fast sweeping/EDT pass. This avoids pseudonormal edge cases entirely.
- **[memory]** SignedDistanceFields.jl is a 2D grid distance-transform utility (used for font/SDF rendering), AdaptiveDistanceFields.jl an octree-interpolated SDF approximator (RegionTrees-based), Descartes.jl a CSG/SDF solid-modelling experiment, DistanceTransforms.jl a Felzenszwalb-type EDT with GPU support. None is a mesh→SDF voxelizer for 3D triangle meshes; their low version numbers in the registry are consistent with limited maintenance, but activity was not checked.
- Meshes.jl `sideof`/`winding` is fine for validation on small cases; an N³ evaluation of an exact generalized winding number is O(N³·T) unless Meshes implements the hierarchical variant (not documented), so do not plan on it for production voxelization.
- On Apple Silicon, ImplicitBVH's Metal.jl support makes a GPU voxelizer plausible, but **[memory]** Metal has no Float64, so geometry kernels must be Float32-clean.
- Background references for the named algorithms **[memory, DOIs not fetched]**: Akenine-Möller, "Fast 3D triangle-box overlap testing" (J. Graphics Tools 2001); Schwarz & Seidel, "Fast parallel surface and solid voxelization on GPUs" (SIGGRAPH Asia 2010); Jacobson, Kavan & Sorkine-Hornung, "Robust inside-outside segmentation using generalized winding numbers" (SIGGRAPH 2013); Möller & Trumbore ray–triangle intersection (1997).

### Gaps
- The contents of XLB's `aabb.py`, `aabb_close.py`, `winding.py` were not read; how `WINDING` computes link distances and what `close_voxels` does exactly is unverified.
- Palabos `voxelizeMeshSurface`/off-lattice internals and OpenLB's `setBouzidiBoundary` usage were not found in fetched sources.
- Did not verify the activity/maintenance state (last commit dates) of SignedDistanceFields.jl, AdaptiveDistanceFields.jl, Descartes.jl, DistMesh.jl; nor inspect the registry leads (`DistanceFields`, `SignedDistanceField`, `VoxelModel`, `VoxelShapes`, `PointInPoly`, `ImplicitGeometries`, `ConstructiveGeometry`).
- No Julia implementation of Barill et al. fast winding numbers was found (search only; registry name search for "winding" returned nothing).
- ImplicitBVH's README does not show an exact ray–triangle routine or a nearest-primitive query; WaterLilyMeshBodies implements its own `closest()` on top. API stability of that internal function is unknown.

---

## 4. Non-watertight meshes, thin walls, resolution choice, moving/rotating geometry

### Takeaway
Every surveyed LBM code either requires watertight/manifold input or produces artifacts without it, so the cheapest robustness measure is to guarantee watertightness at the source (build123d solids + `Mesher`'s manifold check) rather than to repair in Julia. Thin shells need either conservative surface voxelization or an explicit thickness (WaterLilyMeshBodies uses a default half-thickness of 1.866 cells).

### Cited Findings
- OpenLB: voxelization artifacts disappeared after closing holes in a non-watertight STL; inlet and outlet openings should be closed. — [OpenLB forum](https://www.openlb.net/forum/topic/stl-voxelization/)
- OpenLB has an option where every octree leaf intersected by the STL becomes an inside node, which "artificially enlarges all details that would otherwise be cut off by the voxelSize". — [OpenLB STLreader doxygen](https://www.openlb.net/DoxyGen/html/d2/d60/classolb_1_1STLreader.html)
- Palabos requires manifold STLs for inside/outside determination. — [Palabos forum](https://palabos-forum.unige.ch/t/stl-construction/1439)
- WaterLilyMeshBodies: `boundary=true` fails if the mesh is not watertight or has inward normals; `boundary=false` treats the mesh as an open shell thickened by `half_thk` (default 1.866 cells). — [WaterLilyMeshBodies.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl)
- FluidX3D tolerates some defects through parity error correction (forward and backward intersection counts compared) and caps stored intersections at 64 per ray. — [FluidX3D kernel.cpp](https://raw.githubusercontent.com/ProjectPhysX/FluidX3D/master/src/kernel.cpp)
- Rust `mesh_to_sdf` documents the same trade-off: ray-cast signing requires watertight meshes; an alternative sign method is suggested for non-watertight ones. — [mesh_to_sdf docs](https://docs.rs/mesh_to_sdf/)
- Winding-number methods are designed for soups/clouds (non-watertight input). — [Barill et al. 2018](https://www.dgp.toronto.edu/projects/fast-winding-numbers/fast-winding-numbers-for-soups-and-clouds-siggraph-2018-barill-et-al.pdf)
- ManifoldPlus is a standalone method for converting triangle soups into watertight manifolds. — [ManifoldPlus](https://arxiv.org/pdf/2005.11621)
- build123d side guards: `Solid(shell)` raises for an unclosed shell (0.14.0); `Mesher.add_shape` warns when the mesh is not manifold/oriented. — [build123d releases](https://github.com/gumyr/build123d/releases); [mesher.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/mesher.py)
- Moving geometry: FluidX3D re-voxelizes per call with rigid-body velocity written into solid cells and a 2-cell bounding-box margin; WaterLilyMeshBodies offers `update!`/`interpolate!` and a narrow-band re-measure. — [FluidX3D lbm.cpp](https://raw.githubusercontent.com/ProjectPhysX/FluidX3D/master/src/lbm.cpp); [WaterLilyMeshBodies.jl](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl)
- Interpolated bounce-back has "higher level of fluctuations in the calculated hydrodynamic force/torque when a solid object moves across the grid lines" compared with immersed-boundary treatment. — [Comparative study IBM vs IBB, Part I](https://arxiv.org/pdf/1906.05445)

### Inferences
- For internal-flow CAD (ducts, manifolds) model the *fluid volume* as the solid in build123d (or subtract the part from a box) so the mesh is closed; inlet/outlet caps are then faces of a closed solid and can be tagged, which matches the OpenLB advice to close inlets/outlets.
- Resolution rules of thumb (engineering judgement, not sourced): tessellation deflection ≪ Δx; walls thinner than ~2–3 Δx must be handled with conservative (triangle–box) voxelization or thickened, because parity voxelization at cell centres can skip them and bounce-back needs at least one solid node between two fluid regions; narrow gaps need ≥ 4–5 fluid nodes for meaningful LBM flow.
- For rigid rotation, transforming the query point into the body frame (WaterLily-style `map(x,t)`) and re-using a static BVH/SDF is far cheaper than re-voxelizing a transformed mesh; an SDF sampled once in the body frame can be interpolated each step. Cells that change from solid to fluid need a refill rule (FluidX3D uses equilibrium at ρ=1).
- Unit/placement pitfalls: build123d is Z-up in mm; glTF export rotates to Y-up; STL has no units — prefer STL/3MF/OBJ/STEP (not glTF) for simulation geometry and apply one explicit affine map (scale, offset) in Julia.

### Gaps
- No quantitative, sourced guideline for minimum cells across thin walls/gaps in LBM was collected.
- Mesh repair inside Julia (hole filling, re-orientation) — no package verified.

---

## 5. Mapping geometry to LBM boundaries: staircase vs curved (q-based) schemes vs immersed boundary

### Takeaway
Halfway bounce-back needs only a solid mask but is first-order for curved walls; Bouzidi-type interpolated bounce-back restores second order and needs, per cut link, the normalized distance q — obtainable either by exact ray–triangle intersection along each link (as XLB/OpenLB do) or from an SDF by root-finding/linear interpolation. Immersed-boundary/BDIM approaches consume the SDF (and its gradient) directly and are smoother for moving bodies.

### Cited Findings
- Bouzidi (BFL) combines bounce-back with linear or quadratic interpolation, is second-order accurate and needs no extrapolation from ghost nodes inside the wall; q = |x_f − x_w| / |x_f − x_b|; q < 1/2 and q ≥ 1/2 are treated differently and q = 1/2 recovers standard link bounce-back. Yu et al. proposed a unified interpolation valid for all q. — [Comparative study IBM vs IBB, Part I](https://arxiv.org/pdf/1906.05445); [Velocity-interpolation bounce-back paper](https://arxiv.org/pdf/1903.01111)
- Both BFL and Guo–Zheng–Shi give second-order spatial convergence while simple bounce-back degrades to first order (in the cited thermal cumulant/central-moment comparison). — [arXiv 2203.01316](https://arxiv.org/pdf/2203.01316)
- A local (single-node) curved-wall scheme reports similar or better accuracy than Bouzidi. — [arXiv 2009.04604](https://arxiv.org/pdf/2009.04604.pdf)
- XLB stores fractional link distances in [0,1] from `wp.mesh_query_ray` per lattice direction for its interpolated bounce-back BC. — [XLB ray.py](https://raw.githubusercontent.com/Autodesk/XLB/main/xlb/operator/boundary_masker/ray.py)
- Cut-link distances can be precomputed into a flattened lookup table (only boundary links stored) on GPU. — [arXiv 2512.01251](https://arxiv.org/html/2512.01251v1)
- Palabos' Guo off-lattice BC makes accuracy independent of STL resolution per a developer statement. — [Palabos forum](https://palabos-forum.unige.ch/t/stl-file-voxelization/2952)
- WaterLily defines all immersed-geometry properties from a signed-distance function plus coordinate map using AD (`AutoBody`), i.e. the SDF is the sole geometry interface of its Boundary Data Immersion Method solver. — [WaterLily.jl paper](https://arxiv.org/pdf/2407.16032)

### Inferences
- Data model suggestion for the Julia solver: `mask::Array{UInt8,3}` (fluid/solid/inlet/outlet/… IDs) + a sparse boundary-link list `(cell_index, direction, q::Float32, region_id)` in the style of the Jaber et al. lookup table; halfway bounce-back is then the special case q = 0.5, so one code path can serve both.
- q from triangles: for each fluid cell adjacent to solid, cast a segment x_f → x_f + c_i against BVH candidates (Möller–Trumbore), q = t_hit ∈ (0,1]. The hit triangle's region ID gives the boundary tag for free. This is exact with respect to the tessellation and does not need a sign.
- q from an SDF φ (φ>0 in fluid): linear estimate q ≈ φ(x_f) / (φ(x_f) − φ(x_b)); refine by a couple of secant/bisection steps on trilinearly interpolated φ. Accuracy is limited by SDF sampling near sharp edges, where the ray method is better.
- **[memory]** Standard linear BFL formulas (not re-fetched): for q < 1/2, f_ī(x_f, t+1) = 2q f_i*(x_f) + (1−2q) f_i*(x_f − c_i); for q ≥ 1/2, f_ī(x_f, t+1) = (1/2q) f_i*(x_f) + ((2q−1)/2q) f_ī*(x_f); moving walls add a momentum term ∝ w_i ρ (c_i·u_w)/c_s². Ginzburg & d'Humières' multireflection (MR) and the later parametrized "LI/MR/ELI" families reach higher (parabolic-exact) accuracy and viscosity independence with TRT; Filippova–Hänel / Mei–Luo–Shyy are the extrapolation-based alternatives with weaker stability.
- Decision guide: start with halfway bounce-back on the voxel mask (validates the pipeline), add linear Bouzidi with ray-derived q for curved static walls, and consider an SDF-driven immersed/partially-saturated approach for moving bodies and optimisation, where force smoothness and differentiability matter more than sharp-wall accuracy.
- Inlet/outlet: keep them axis-aligned planes on domain faces whenever the CAD allows it (tag by region ID → Zou-He/regularised/NEBB or equilibrium BCs); curved or oblique inlets are much harder than curved walls.

### Gaps
- Original papers (Bouzidi et al. 2001; Yu, Mei & Shyy 2003; Ginzburg & d'Humières 2003; Guo, Zheng & Shi 2002) were not fetched; formulas above are from memory.
- No sourced comparison specific to Ginzburg's multireflection vs Bouzidi was retrieved.
- Details of WaterLily's BDIM kernel width and how it would translate to an LBM forcing term were not researched (belongs to solver-design scope).

---

## 6. Optimization loops: parametric build123d → geometry → SDF; differentiability

### Takeaway
The build123d/OCCT path is a black box for AD: it suits outer-loop, gradient-free or finite-difference parametric studies. For gradient-based shape/topology optimisation, a pure-Julia implicit (SDF / level-set / density) geometry representation is preferable, with build123d used at the ends (initial geometry import, final geometry export/verification).

### Cited Findings
- WaterLily is described as a differentiable solver in which AD is used extensively to derive immersed-geometry properties from a user-defined SDF and coordinate map. — [WaterLily.jl paper](https://arxiv.org/pdf/2407.16032)
- XLB is a "fully differentiable" LBM library (JAX), but its mesh maskers exist only for the Warp/Neon backends, not JAX. — [XLB docs](https://autodesk.github.io/XLB); [XLB mesh_boundary_masker.py](https://raw.githubusercontent.com/Autodesk/XLB/main/xlb/operator/boundary_masker/mesh_boundary_masker.py)
- LBM topology optimisation precedents: level-set boundary expressions with sensitivities from the adjoint lattice Boltzmann equation (Yaji et al.); discrete adjoint LBM integrated with the primal solver on multi-GPU for 3D mixers/heat exchangers (Łaniewski-Wołłk & Rokicki); adjoint lattice kinetic scheme for unsteady thermal-fluid problems (Tanabe, Yaji, Ushijima 2024); LBM with a porosity (Stokes–Brinkman hybrid) model where topology changes via node porosity. — [Yaji et al. JCP 2014](https://repository.kulib.kyoto-u.ac.jp/dspace/bitstream/2433/189430/1/j.jcp.2014.06.004.pdf); [arXiv 1501.04741](https://arxiv.org/pdf/1501.04741); [arXiv 2411.03090](https://arxiv.org/html/2411.03090v1); [UiS thesis](https://uis.brage.unit.no/uis-xmlui/handle/11250/2786285)
- A 2026 arXiv paper titled "Differentiable Voxelization of Surface Representations" exists (title only seen; content not read). — [arXiv 2608.15934](https://arxiv.org/pdf/2608.15934)
- Enzyme.jl is at 0.13.221 in the registry (actively released). — local registry
- Meshing.jl 0.7.1 and MarchingCubes.jl 0.1.11 are registered (SDF → triangle mesh direction). — local registry
- build123d can import meshes back: `Mesher.read` accepts `.3mf`/`.stl` and returns shapes (Solid if manifold, else Shell). — [mesher.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/mesher.py)

### Inferences
- Why CAD-in-the-loop gradients are poor: parameter → B-rep → tessellation → voxel mask is piecewise constant (mask) or non-smooth (triangle connectivity changes), and OCP offers no derivatives. Finite differences work only on smooth outputs (e.g. SDF sampled on the lattice, or q values) with step sizes above tessellation noise, and cost one CAD rebuild + voxelization per parameter.
- Smooth-geometry recipe for LBM: design variables → SDF φ(x; p) in Julia (primitives + smooth min/max CSG, B-spline/NURBS curves à la ParametricBodies, or a level-set grid) → smooth indicator/porosity ε = H_δ(φ) with a regularised Heaviside of width ~1–2 Δx → partial bounce-back or Brinkman-type forcing in the collision step. Everything is ForwardDiff/Enzyme-compatible, and the same φ gives q for a sharp-wall verification run.
- A minimal in-house SDF kernel (sphere, box, cylinder, capsule, extruded 2D polygon/spline, union/intersection/difference with smooth variants, affine transforms) is small, GPU-friendly and AD-friendly; it is the same abstraction WaterLily's `AutoBody` uses, so interop/validation against WaterLily is straightforward.
- Round trip to CAD: iso-surface the optimised φ with MarchingCubes.jl/Meshing.jl → STL → `Mesher.read`/`import_stl` in build123d for inspection, Boolean with mounting features, or manual re-parametrisation.
- If build123d must stay in the loop (few parameters, manufacturing constraints encoded in CAD), run it through PythonCall in-process, cache by parameter hash, and use derivative-free or surrogate/Bayesian optimisers; or derive shape sensitivities on the surface (adjoint) and project onto parameter-induced surface displacements obtained by finite-differencing the tessellated vertices.

### Gaps
- No source found for an existing Julia differentiable LBM with SDF-parametrised geometry (may be covered by the other researchers' notes).
- Partial bounce-back / Brinkman-penalisation formulations for LBM were not sourced here.
- Differentiable CAD kernels (e.g. AD through OCCT) were not investigated.

---

## 7. Output and visualization

### Takeaway
WriteVTK.jl (ParaView) and Makie.jl are both current in the registry and are already the tools used by the adjacent WaterLily ecosystem; nothing geometry-specific blocks them.

### Cited Findings
- WriteVTK 1.22.0 and Makie 0.24.17 are the latest registered versions (2026-12-06). — local registry ([JuliaRegistries/General](https://github.com/JuliaRegistries/General))
- WaterLilyMeshBodies depends on WriteVTK (compat `1.21.2 - 1`), i.e. mesh bodies are written to VTK alongside fields in that ecosystem. — local registry
- FluidX3D-style solvers treat geometry as a per-cell flag field, which is directly writable as cell/point data. — [FluidX3D kernel.cpp](https://raw.githubusercontent.com/ProjectPhysX/FluidX3D/master/src/kernel.cpp)

### Inferences
- **[memory]** Write lattice fields as VTK ImageData (`vtk_grid(name, x, y, z)` with ranges → `.vti`), group time steps with `paraview_collection` (`.pvd`); write the mask/region-ID array, the SDF, and a per-cell max-q diagnostic so that voxelization errors are visible in ParaView next to the original STL (ParaView reads STL natively).
- **[memory]** Makie: `GLMakie` works on macOS/Apple Silicon; `mesh!` renders `GeometryBasics.Mesh` loaded by MeshIO, `volume`/`contour`/`heatmap` with `Observable`s give in-situ slices and iso-surfaces; overlay the φ=0 iso-surface on the CAD mesh as the standard geometry sanity check.
- A voxelization regression test that is cheap to automate: compare voxel volume (count × Δx³) and surface-region areas against build123d's exact `solid.volume` / `face.area` and check convergence with Δx.

### Gaps
- WriteVTK/Makie API details were not re-verified against current docs in this session.

---

## 8. Recommended concrete pipeline (synthesis)

### Takeaway
Primary: build123d `Mesher`/tessellation per boundary region (welded, manifold-checked) → MeshIO/GeometryBasics → in-house column-parity voxelizer + link-ray q computation accelerated with ImplicitBVH.jl → mask + sparse link table → halfway BB / Bouzidi. Keep a pure-Julia SDF path (AutoBody-style) in parallel for optimisation, and Gmsh.jl-on-STEP and PythonCall as fallbacks/upgrades.

### Cited Findings
- All component facts are cited in sections 1–7; key enablers: build123d 0.14.0 exporters and `Mesher` manifold check ([exporters3d.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/exporters3d.py), [mesher.py](https://raw.githubusercontent.com/gumyr/build123d/dev/src/build123d/mesher.py)); MeshIO formats ([MeshIO.jl](https://github.com/JuliaIO/MeshIO.jl)); ImplicitBVH on CPU/Metal ([ImplicitBVH.jl](https://github.com/StellaOrg/ImplicitBVH.jl)); FluidX3D column-ray algorithm ([release v2.1](https://github.com/ProjectPhysX/FluidX3D/releases/tag/v2.1)); XLB link-ray q ([ray.py](https://raw.githubusercontent.com/Autodesk/XLB/main/xlb/operator/boundary_masker/ray.py)); WaterLilyMeshBodies as reference implementation ([repo](https://github.com/WaterLily-jl/WaterLilyMeshBodies.jl)).

### Inferences
Proposed stages (named packages, with fallbacks):

1. **CAD (Python, build123d 0.14.x)** — model the fluid volume (or body in a box) as a valid `Solid`. A small export script: tessellate once with `linear_deflection ≈ 0.05 Δx_phys`, split triangles by owning face into regions `wall`, `inlet`, `outlet`, … chosen with build123d selectors; write `geom_<region>.stl` (binary) or one OBJ per region, plus `geom.json` (units, bbox, region list, for planar regions: origin + normal, exact volume/areas for regression tests) and `geom.step` for archival. Fallback: `Mesher` → single 3MF/STL when regions are not needed.
2. **Read (Julia)** — `FileIO.load` (MeshIO 0.5.x) → `GeometryBasics.Mesh`; weld duplicate vertices if adjacency is needed; concatenate regions keeping a per-triangle `region_id::UInt8`; apply the affine map to lattice units from `geom.json`. Fallback A: `Gmsh.jl` reads `geom.step`, meshes surfaces only, returns triangles tagged by CAD surface entity (no Python needed at run time). Fallback B: PythonCall + CondaPkg calling build123d in-process (parametric sweeps).
3. **Solid mask** — column ray casting along the axis of smallest cross-section with parity + consistency check (FluidX3D algorithm), threads first, KernelAbstractions later; triangle binning on the 2D ray grid or ImplicitBVH for acceleration. Fallback for dirty meshes: conservative triangle–box surface voxelization + flood-fill from a known fluid seed. Validation oracle on small cases: `Meshes.sideof` / `WaterLilyMeshBodies.MeshBody(...; boundary=true)`.
4. **Boundary links and q** — for each fluid cell with a solid neighbour along c_i, segment–triangle intersection against BVH candidates → `(cell, i, q, region_id)`; store as a struct-of-arrays link table. Default q = 0.5 where no hit is found (and log it).
5. **Optional SDF** — narrow-band unsigned distance from the BVH closest-triangle query, signed by the mask from step 3; used for IBM/BDIM-style forcing, smooth porosity, wall-distance models and visual checks.
6. **Boundary conditions** — region IDs → BC objects: `wall` → halfway BB (baseline) or linear Bouzidi using q; `inlet`/`outlet` → planar velocity/pressure BCs.
7. **Optimisation track** — pure-Julia SDF primitives/level set → smooth porosity or q, differentiable with ForwardDiff/Enzyme; MarchingCubes.jl/Meshing.jl → STL → build123d for the CAD round trip.
8. **Output** — WriteVTK `.vti`/`.pvd` (mask, region ID, SDF, fields) + Makie for in-situ slices.

Risk notes: build123d is pre-1.0 with breaking changes in most minor releases and a possible kernel-binding change in 0.15 (unverified) — pin the version in the export environment and keep the Julia side dependent only on mesh files + JSON, not on the Python API. Per the project's rules, exploratory Julia code goes in `scripts/` (Literate format), reusable logic in `src/`, and any new Julia dependency has to be added by the human (`] add MeshIO FileIO GeometryBasics ImplicitBVH WriteVTK` etc.).

### Gaps
- The pipeline has not been prototyped; performance numbers for ImplicitBVH-based link-ray queries at LBM scale (10⁷–10⁸ cells) on Apple Silicon are unknown.
- Whether to adopt WaterLilyMeshBodies as a dependency (it pulls in WaterLily itself) or just mirror its `closest()` approach is an open design decision.
