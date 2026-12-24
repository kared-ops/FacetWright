# Facetwright

Portable, fully offline Windows app that turns meshes into CAD-ready solids
and adds printable surface textures.

## Features
- **Mesh to STEP**: STL, OBJ and OpenSCAD (.csg) become solid STEP bodies.
  Gaps, flipped normals and self-crossings are repaired, and a CAD kernel
  checks the result, so a "solid" that opens as loose surfaces is never saved.
- **Surfaces to one solid**: a STEP made of loose surfaces that CAD could not
  knit (or an STL exported from them) becomes one closed solid - joined exactly
  by the CAD kernel, or rebuilt from the enclosed volume when it cannot close.
- **Exact rounds**: clean round holes become true cylinders; adaptive mode can
  rebuild cylinders, cones and spheres everywhere instead of triangles.
- **Surface textures**: faceted rock / low-poly pyramids, stone grit, grooves
  and a brick wall (regular or hand-laid). Holes, tight rounds and edges can
  stay smooth; untextured rounds come out smoother than in the original file.
- **Pick or paint the area**: click whole faces or paint any area with a brush.
  Only that area is remeshed - every other face keeps its exact shape.
- **Live 3D preview** with an estimate of how heavy the STEP file will be.

## Download and run
1. Download the zip from the **Releases** page.
2. Unzip it anywhere (a USB stick works too).
3. Start `Facetwright.cmd`.

A Python and CAD runtime is included: nothing is installed, nothing is
written outside the folder, and the app makes no network connections.
Windows may show "unknown publisher" for a downloaded copy - right-click the
zip > Properties > Unblock before unzipping, or choose More info > Run anyway.

The full manual is in `README.txt`.

## Repository layout
- `app/` - the program (Python)
- `Facetwright.cmd` - launcher
- `runtime/` - not in the repository (third-party binaries, ~240 MB);
  it comes with the release zip.

## Built with
Python, NumPy, PySide6 (Qt) and the FreeCAD / Open CASCADE geometry kernel.

## Licence
Facetwright's code is MIT licensed - see [LICENSE](LICENSE).
The bundled runtime contains third-party software under its own licences
(LGPL, Apache, BSD, ...) - see [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt).
