# Facetwright

Portable, fully offline Windows app that turns meshes into CAD-ready solids
and adds printable surface textures.

**On Printables:** https://www.printables.com/app/97WpMRA

## Features
- **Mesh to STEP**: STL, OBJ and OpenSCAD (.csg) become solid STEP bodies.
  Gaps, flipped normals and self-crossings are repaired, and a CAD kernel
  checks the result, so a "solid" that opens as loose surfaces is never saved.
- **Surfaces to one solid**: a STEP made of loose surfaces that CAD could not
  knit (or an STL exported from them) becomes one closed solid - joined exactly
  by the CAD kernel, or rebuilt from the enclosed volume when it cannot close.
- **Exact rounds**: clean round holes become true cylinders; adaptive mode can
  rebuild cylinders, cones and spheres everywhere instead of triangles.
- **Surface textures**: faceted rock / low-poly pyramids, small stones, grooves
  and a brick wall (regular or hand-laid). Holes, tight rounds and edges can
  stay smooth; untextured rounds come out smoother than in the original file.
  Saved as a solid STEP for CAD, an STL for 3D printing, or both.
- **Pick or paint the area**: click whole faces or paint any area with a brush.
  Only that area is remeshed - every other face keeps its exact shape.
- **Align two parts**: click the matching place on a lid and a body, see them put
  together, and get one pattern running across both. Screwed parts: the closed
  position can be calculated from their threads and checked in a cut view.
- **Live 3D preview** with an estimate of how heavy the STEP file will be.
- **Checked files**: textured STEP and STL files are repaired, written, read back
  and searched for gaps, crossings and folded faces.
- **RAM limit you choose**: 4 to 24 GB, for conversion and texture export.

## Download and run
1. Download the zip from the **Releases** page.
2. Unzip it anywhere (a USB stick works too).
3. Start `Facetwright.cmd`.

A Python and CAD runtime is included: nothing is installed, nothing is
written outside the folder, and the app makes no network connections.
Windows may show "unknown publisher" for a downloaded copy - right-click the
zip > Properties > Unblock before unzipping, or choose More info > Run anyway.

## Step by step

### Convert a mesh to a solid STEP
1. Action: **Convert STL → STEP (solid)**.
2. Click the dashed box and choose your `.stl` file(s).
3. Keep the settings, or change one of these:
   - scan or organic shape: set **Light for CAD** to max 30 000 faces;
   - holes to edit in CAD: set **Surfaces** to *Adaptive medium*;
   - loose surfaces or overlapping bodies: tick **Make ONE solid**.
4. Click **Convert**. "Clean solid" means that no fault was found.

A STEP made of loose surfaces? Use **Surface STEP → one solid STEP** instead.

### Put a texture on a part
1. Action: **Surface texture (STEP / STL)**.
2. Click the dashed box and choose an `.stl`, `.obj` or `.step` file.
3. Choose a **Preset**, or set the pattern, size and height yourself.
4. Click **Preview...** and adjust the settings; the preview follows.
5. Under **Save as** choose STEP (CAD), STL (3D printing) or both.
6. Click **Generate**.

### Texture only some areas
1. In the preview click **Pick faces...**.
2. **Whole face**: click a face to pick it (orange), click again to remove it.
   **Paint** / **Erase**: brush any area with the left mouse button; the right
   button rotates the part.
3. Click **Pick faces...** again to see the texture, then **Generate**.

### Line up the pattern on a lid and a body
1. Add both files to the list and choose the pattern (grooves line up best).
2. Click **Preview...**, then **Align two parts...**.
3. Screwed parts with modelled threads: click **Find from thread**. For the best
   result, export both files closed, in the position they have in the CAD assembly.
   Other parts: click a place at the seam on part 1, then the same place on part 2.
4. Check the closed parts with **Show cut**. Overlaps are red.
5. Click **Generate** and make a test print.
6. Pattern a little off? Measure the difference along the seam, enter it in mm,
   choose left or right, and generate and print part 2 again.

Every setting is explained in the full manual, `README.txt`.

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
