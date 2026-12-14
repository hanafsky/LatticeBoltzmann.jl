// The channel_cylinder shape of channel_cylinder.py, meshed by Gmsh instead of build123d.
// Used to check `lbm_export.py import` on the STL of another tool (scripts/52_stl_import.jl):
//
//     gmsh python/examples/channel_cylinder.geo -2 -format stl -o channel_gmsh.stl
//     uv run python/lbm_export.py import channel_gmsh.stl -o out/channel_gmsh --unit m \
//         --kind inlet=inlet --kind outlet=outlet
//
// The STL has one solid per physical surface, named after it (inlet, outlet, cylinder, wall).
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 2.2, 0.41, 0.2};
Cylinder(2) = {0.2, 0.2, 0, 0, 0, 0.2, 0.05};
BooleanDifference(3) = { Volume{1}; Delete; }{ Volume{2}; Delete; };
eps = 1e-6;
inlet() = Surface In BoundingBox{-eps, -eps, -eps, eps, 0.41 + eps, 0.2 + eps};
outlet() = Surface In BoundingBox{2.2 - eps, -eps, -eps, 2.2 + eps, 0.41 + eps, 0.2 + eps};
cylinder() = Surface In BoundingBox{0.15 - eps, 0.15 - eps, -eps, 0.25 + eps, 0.25 + eps, 0.2 + eps};
Physical Surface("inlet") = inlet();
Physical Surface("outlet") = outlet();
Physical Surface("cylinder") = cylinder();
Physical Surface("wall") = Surface{:};
Physical Surface("wall") -= {inlet(), outlet(), cylinder()};
// Element size; command-line -setnumber cannot override these, so the script edits them
Mesh.MeshSizeMax = 0.05;
Mesh.MeshSizeFromCurvature = 64;
Mesh.StlOneSolidPerSurface = 2;
