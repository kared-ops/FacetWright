=========================================================================
  FACETWRIGHT 2.7  -  USER MANUAL
  Portable, offline converter: STL / OBJ / OpenSCAD / surface STEP ->
  solid STEP,
  plus a surface-texture generator.
  Made by Karel Dada and Claude (Anthropic)
=========================================================================

 Tip: use Ctrl+F in Notepad and search for a section number, e.g. "[7]".


CONTENTS
--------
  [1]  Main functions at a glance
  [2]  Quick start (4 short recipes)
  [3]  The main window, part by part
  [4]  Convert STL -> STEP: settings explained
  [5]  Surface STEP -> one solid STEP
  [6]  Convert OpenSCAD (.csg) -> STEP
  [7]  Surface texture -> STEP
  [8]  Results, the log and the estimates
  [9]  Which settings for which part
  [10] Troubleshooting / FAQ
  [11] Moving to another computer, removing the app
  [12] Privacy and security
  [13] What is inside the folder
  [14] Version history


=========================================================================
[1]  MAIN FUNCTIONS AT A GLANCE
=========================================================================

 >> STL -> SOLID STEP
    Turns a triangle mesh into a closed, valid solid that every CAD
    program (SolidWorks, Fusion, FreeCAD, Inventor...) can open as a body.
    - Automatic mesh repair: gaps, flipped triangles, duplicates, junk
      pieces, slivers, self-intersections, touching walls.
    - Flat areas merged into single faces (lossless).
    - Every result is checked before it is saved: closed solid, same
      volume, same number of through-holes. A broken file is never saved.

 >> SURFACES -> ONE SOLID
    A STEP made of loose surfaces that CAD could not knit (or an STL
    exported from such surfaces) becomes ONE closed solid. The CAD kernel
    joins the surfaces and keeps them exact; if they cannot close (gaps,
    doubled, floating or missing surfaces), the solid is rebuilt from the
    volume they enclose. See [5].

 >> CLEAN ROUND HOLES
    Round holes of a mesh become TRUE cylinders with exact round edges
    (fitted diameter), the rest of the part stays exact.

 >> ADAPTIVE SURFACES (for editing in CAD)
    Holes, pins, fillets, chamfers, countersinks and spheres become TRUE
    cylinders / cones / spheres - one face you can select, measure and
    re-dimension. Much lighter files.

 >> LIGHT FOR CAD
    Limits the face count (15k - 100k) so heavy scans and organic parts
    open in seconds instead of many minutes - holes are never closed.

 >> OPENSCAD -> EXACT CAD SOLID
    Cubes, cylinders, spheres, extrusions and booleans from a .csg export
    become an exact solid - no triangles at all.

 >> SURFACE TEXTURE
    Covers a part (STL / OBJ / STEP) with a texture and saves it as a
    solid STEP: faceted rock / pyramids, stone grit or grooves.
    - Live 3D preview.
    - PICK FACES: click whole faces, or PAINT / ERASE any area with a
      brush - exactly where the texture goes. Unpicked faces keep the
      part's own surface.
    - Holes and slots kept smooth and true to size (unless you pick them).
    - Clean edges: texture fades out before sharp edges, for CAD work.
    - Untextured faces stay exactly on the original surface.

 >> CHECKS AND ESTIMATES
    Estimated conversion time and CAD opening time for every file,
    optional independent CAD-kernel check and Dimension check against
    the original STL.

 >> SAFE AND PORTABLE
    100 % offline, nothing installed, nothing left behind on the
    computer, runs from a USB stick. Hard RAM limit you choose.


=========================================================================
[2]  QUICK START
=========================================================================

 Start the app: double-click "Facetwright.cmd" in the Facetwright folder.
 (A black window flashes for a moment, then the app opens.)
 Desktop icon: right-click "Facetwright.cmd" > Show more options >
 Send to > Desktop (create shortcut).

 RECIPE A - make a CAD solid from an STL
   1. Action: "Convert STL -> STEP (solid)".
   2. Click the dashed box and choose your .stl file(s).
   3. Leave the settings as they are (Triangles, Exact, Repair on).
      Scan or organic part? Set "Light for CAD" to "Light - max 30 000".
      Want exact holes to edit in CAD? Set Surfaces to "Adaptive medium".
   4. Click "Convert". Status "clean solid" = done. The .step is next to
      the .stl (or in the Output folder you chose).

 RECIPE B - put a texture on a part
   1. Action: "Surface texture -> STEP (solid)".
   2. Click the dashed box and choose the .stl / .obj / .step file.
   3. Choose a Preset (e.g. "Faceted rock 5 mm (random)").
   4. Click "Preview..." and wait for the first preview (seconds to a
      few minutes for very big files). Change settings - the preview
      updates in 1 - 3 s.
   5. Only some faces? Texture on: "Picked faces", then click the faces
      in the preview window (they turn orange).
   6. Click "Generate". Result: textured solid STEP.

 RECIPE C - OpenSCAD model to an exact CAD solid
   1. In OpenSCAD: File > Export > Export as CSG (.csg).
   2. Action: "Convert OpenSCAD (.csg) -> STEP (solid)".
   3. Choose the .csg file, click "Convert".

 RECIPE D - surfaces that CAD could not knit -> one solid
   1. In your CAD: export the surface body as STEP.
   2. Action: "Surface STEP -> one solid STEP".
   3. Choose the .step file, click "Convert". The result is saved as
      "<name>_solid.step"; the log says whether the surfaces were joined
      exactly or the solid had to be rebuilt.
   Only an STL of the surfaces? Use RECIPE A with "Make ONE solid" on.


=========================================================================
[3]  THE MAIN WINDOW, PART BY PART
=========================================================================

 From top to bottom:

 ACTION          What to do:
                   Convert STL -> STEP (solid)              see [4]
                   Surface STEP -> one solid STEP           see [5]
                   Convert OpenSCAD (.csg) -> STEP (solid)  see [6]
                   Surface texture -> STEP (solid)          see [7]
                 The settings below change with the action.

 SETTINGS        The options of the chosen action. Hover the mouse over
                 any setting for a short explanation.

 DASHED BOX      "Click here to add ... file(s)". Opens the app's own
                 file chooser (it remembers no folders, on purpose - see
                 [12]). You can choose several files at once.
                 Dragging files into the window is switched off.
                 Files of the wrong type for the action are skipped.

 FILE LIST       One row per file:
                   Input file     the source file
                   Output name    double-click to rename; ".step" is
                                  added automatically, characters
                                  Windows does not allow become "_"
                   Est. time      estimated conversion time
                   Opens in CAD   estimated time to open the STEP
                                  (after converting: the real value)
                   Status         result, see [8]
                 Buttons: "Remove selected", "Clear list".

 OUTPUT FOLDER   Where the .step files go. Empty = next to each input
                 file. "Browse..." to choose a folder.

 CONVERT /       Starts the action for all files in the list (the
 GENERATE        button says "Generate" for textures).
 CANCEL          Stops the running job; nothing half-finished is saved.

 PROGRESS + LOG  What is happening now. The log lists every check,
                 repair and NOTE - read it when the status is not
                 "clean solid".


=========================================================================
[4]  CONVERT STL -> STEP: SETTINGS EXPLAINED
=========================================================================

 SURFACES
   Triangles (default)  every triangle becomes a flat STEP face (flat
                        areas merged). Quality and Light apply.
   Adaptive fine / medium / coarse  - best when you want to EDIT in CAD:
     * holes, pins, bosses, fillets, chamfers, countersinks and spheres
       become TRUE cylinders / cones / spheres (exact diameter);
     * flat faces stay exact;
     * everything else is simplified within
         fine 0.05 mm    medium 0.2 mm    coarse 0.5 mm (lightest);
       never more than 1 % of the part size;
     * deliberate polygons stay polygons: a shape is made round only if
       it has at least 16 segments per turn (a hexagon stays a hexagon).
     Examples: gear holder - 25 exact holes, 385 faces;
               test part   - 49k triangles -> 3 670 faces (max 0.09 mm).
     Safety: if ANY check fails, the normal triangle version is saved
     instead, with a NOTE - you never get a broken file.
     Not made exact: corners where 3 fillets meet, doughnut shapes
     (torus). Organic parts / scans gain little (nothing round to find).
     Very big meshes (over ~300 000 triangles) search for round faces
     for a limited time (~1.5 min); the rest stays simplified triangles.

 QUALITY / SPEED slider   (Triangles mode)
   Exact   every triangle kept (lossless)      biggest file, slowest
   High    max deviation 0.01 mm
   Medium  max deviation 0.025 mm
   Low     max deviation 0.05 mm
   Draft   max deviation 0.1 mm                smallest file, fastest
   The deviation is measured, not guessed. A simplification that would
   exceed it, open the solid or change the number of holes is rejected.
   * CAD-made parts (brackets, housings): use Exact - simplifying would
     not help, the app keeps the exact version anyway.
   * Curved / organic models (springs, scans, lattices): use Draft.
       helix 157k triangles: Exact 154k faces, >15 min to open;
                             Draft 23k faces, 33 s (max 0.06 mm).

 LIGHT FOR CAD   (Off / 15k / 30k / 60k / 100k faces)
   Limits the number of STEP faces. Simplifies further than the Quality
   slider, but never closes or opens a hole, never breaks the solid and
   never moves the surface more than 0.5 mm (1 % of size above 50 mm).
   Recommended: "Light - max 30 000" for scans and organic shapes; Off
   for CAD-made parts.
     gyroid 3.7M triangles + Light 30k: 29k faces, max 0.11 mm, all 29
     holes kept, converted in 3 min, opens in 23 s.
   Cannot make light: rough-textured surfaces (the texture IS the shape)
   and lattices with hundreds of thin holes. The lightest valid version
   is saved instead, with a NOTE.

 MAX RAM   (1 - 24 GB)
   Hard limit enforced by Windows - the conversion can never use more,
   so the computer stays responsive. Less RAM does not lower quality.
   The conversion needs ~1.5 MB per 1000 triangles; the CAD-kernel check
   needs ~20-25 MB per 1000 STEP faces and is skipped (with a NOTE) if it
   does not fit. The log shows the peak RAM used.

 REPAIR MESH AUTOMATICALLY   (on)
   Removes duplicates and junk fragments, fills gaps, fixes slivers,
   orients all faces outward, separates triangles that cut through each
   other (moves < 0.05 mm), pulls apart walls touching face to face.
   A body inside another body is a cavity only if the STL says so.

 INDEPENDENT CAD-KERNEL CHECK   (on)
   The real CAD kernel (OpenCASCADE, used by FreeCAD) loads the finished
   STEP and confirms a valid solid. Slower, needs more RAM.

 DIMENSION CHECK   (off)
   After saving, compares the STEP with the ORIGINAL STL: size and
   position per axis, volume, surface area, surface distance both ways.
   If something differs more than allowed, the status becomes "solid,
   see notes" and the note says how much and where (X Y Z). The saved
   file is never changed by this check. Costs one more opening of the
   STEP plus up to ~2 minutes.

 MAKE ONE SOLID   (off)
   For meshes exported from SURFACES (every CAD face on its own, not
   knitted) or made of several overlapping bodies:
     1. touching surfaces are sewn together (seams, gaps up to 0.2 mm);
     2. overlapping closed bodies are fused into one by the CAD kernel
        (exact boolean union);
     3. if the surfaces still do not close (missing walls, doubled or
        floating surfaces), ONE solid is rebuilt from the volume they
        enclose. Flat faces lie on the original surfaces; sharp edges
        and details smaller than about 0.1 mm are approximated - the
        result gets a NOTE saying so. Takes several minutes. A rebuilt
        surface is never perfectly flat, so Light for CAD is set to
        30 000 faces automatically (unless you chose a limit).
   Bodies that do not touch each other stay separate solids (NOTE).
   Even with this option off, an STL made of loose surface patches is
   sewn along its seams before the normal repair.

 CLEAN ROUND HOLES   (off; Triangles mode)
   Plain round holes - through holes and flat-bottom blind holes whose
   rims lie on flat faces square to the hole - are filled and cut again
   by the CAD kernel as TRUE cylinders: one round face per hole, exact
   circular edges, the diameter fitted to the mesh (at least 16 facets
   per turn). The flat face around each hole becomes one face with a
   clean round opening. CAD can measure and mate them.
     bearing holder: 5 holes of 3 mm made exact, 3 175 -> 3 060 faces;
     bike light:     2 holes of 4 mm made exact,   503 ->   437 faces.
   Left as they are (the log lists them): countersunk / chamfered holes,
   slots, holes on a slope and holes that cut into each other. The
   result is checked (one valid solid, volume as expected); if anything
   is off, the normal faceted holes are kept.
   Adaptive mode makes holes exact by itself, so the option is greyed
   out there.

 WHAT HAPPENS DURING A CONVERSION
   1. Check the mesh (open edges, flipped triangles, bodies, volume,
      through-holes).
   2. Repair (if on).   3. Simplify (Quality / Light / Adaptive).
   4. Merge flat areas. 5. Write the closed solid (cavities as voids).
   6. Re-read the STEP and check: closed, same volume, same holes
      ("holes stay holes"), plus the CAD-kernel check if on.
   The file is saved only if these checks pass.
   If the target .step is open in a CAD program, it is saved as
   "name (1).step" instead of being lost.

 UNITS: STL has no units; millimetres are assumed. A part smaller than
 1 mm gets a NOTE (it was probably exported in metres or centimetres).


=========================================================================
[5]  SURFACE STEP -> ONE SOLID STEP
=========================================================================

 For STEP files that are only SURFACES - typically a body built from
 several surfaces that CAD refused to knit / sew into a solid.
 The input file is never changed; the result is "<name>_solid.step".

 1. EXACT (tried first, takes seconds)
    The CAD kernel joins the surfaces at growing tolerances (0.00001 mm
    up to 0.2 mm, at most ~1.5 minutes): edges that nearly touch become
    shared, every closed
    shell becomes a solid and overlapping solids are fused. The exact
    surfaces (planes, cylinders, free-form) are kept - log: "sewn into 1
    closed solid at ... mm (exact surfaces kept)".

 2. MESH (only if 1 cannot close it)
    Every surface is triangulated finely (0.005 mm) and the part goes
    through the STL route with "Make ONE solid" on: seams sewn, gaps
    closed, overlapping bodies fused; if it still does not close, ONE
    solid is rebuilt from the volume the surfaces enclose (see [4],
    MAKE ONE SOLID). The result is a faceted solid; Quality, Light for
    CAD and Clean round holes apply.

 Typical reasons why CAD cannot knit surfaces - all handled here:
   * gaps between neighbouring surfaces (export tolerance);
   * surfaces lying on top of each other (doubled faces, text / decal
     faces on a face);
   * a part made of several overlapping shells;
   * a missing narrow strip of wall (closed if under ~0.15 mm).
 A really missing face (a big opening in the surface model) cannot be
 guessed reliably: small flat openings are capped, a big one can leave
 that area thin or missing in the rebuilt solid - check it in CAD.


=========================================================================
[6]  CONVERT OPENSCAD (.csg) -> STEP
=========================================================================

 In OpenSCAD: File > Export > Export as CSG (.csg).
 * Cubes, cylinders, cones, spheres, linear / rotate extrusions of
   squares, circles and polygons, and union / difference / intersection
   become an EXACT CAD solid (true round faces, no triangles).
   Circles with $fn of 8 or less stay polygons, as OpenSCAD draws them.
 * Files made only of polyhedra are converted like an STL, with all the
   STL options.
 * hull(), minkowski(), offset(), text(), import() need OpenSCAD itself:
   render with F6, export as STL and use [4]. The log tells you.
 * .scad source files are not supported. The .csg file is only READ by a
   strict parser - nothing in it is ever executed.


=========================================================================
[7]  SURFACE TEXTURE -> STEP
=========================================================================

 Input: STL, OBJ or STEP (a closed body). Output: textured solid STEP
 (optionally also a textured STL for 3D printing).

 WORKFLOW
   1. Add the file, choose a Preset or set the pattern yourself.
   2. Click "Preview..." - see [6.4].
   3. Optional: Texture on = "Picked faces" and click faces - see [6.5].
   4. Click "Generate". The STEP is exactly what the preview shows.

 [6.1] PATTERNS
   Facets       low-poly pyramids / faceted rock. Every facet is one flat
                triangle - the LIGHTEST STEP, opens fast in CAD.
                Randomness 0 % = regular pyramids, 100 % = natural rock.
   Stone grit   smooth random bumps of mixed size (heavier STEP).
   Grooves      parallel stripes in one direction (Rotation).
   Brick wall   raised bricks (2 : 1, every second row shifted by half a
                brick) with sunken mortar joints. Size = brick height.
                On side walls the rows stay horizontal; on top / bottom
                faces Rotation turns the rows. Joints are cut into the
                mesh, so they come out straight and crisp. Randomness
                0 % = machine-laid, 100 % = hand-laid old wall (bricks of
                slightly different length, depth and tilt, uneven joints,
                worn edges, weathered faces). Looks best on
                flat or gently curved walls; on strongly curved shapes
                the bricks change direction where the wall turns past
                45 degrees.

 [6.2] SETTINGS
   Preset        ready-made settings; changing any value -> "Custom".
   Size          one pyramid / stone / stripe, 1 - 15 mm. The working
                 mesh follows it automatically. On big parts the
                 smallest Size is raised so the STEP stays under
                 ~40 000 faces.
   Height        how far the texture rises: at most 30 % of Size
                 (Facets), 25 % (Stone grit), 20 % (Grooves, Brick wall),
                 max 2 mm.
   Randomness    (Facets, Brick wall) Facets: 0 % regular ... 100 %
                 faceted rock. Bricks: 0 % machine-laid ... 100 % old
                 hand-laid wall. The
                 same file + settings always give the same result.
   Rotation      (Facets, Grooves, Brick wall) turns the grid / groove /
                 brick-row direction.
   Texture on    Whole part
                 Outside only (inner walls of a tray / ring / frame stay
                   smooth)
                 Top faces only / Bottom faces only / Side walls only
                 Picked faces (you click them in the preview)
   Clean edges   0 - 5 mm (off): the texture fades out towards sharp
                 edges; the first half stays exactly flat. Edges stay
                 crisp and faces next to them can still be picked and
                 measured in CAD. Costs more STEP faces.
   Keep holes and slots smooth
                 holes, slots and cut-outs (up to 50 mm across) get no
                 texture - true to size for screws / pins. The log lists
                 them (d3.0 = round hole 3 mm, 14.0x8.0 = slot).
                 >> A hole you PICK by hand gets the texture anyway.
   Keep tight rounds smooth
                 texture fades out where the part is rounded tighter
                 than 2 x Size. >> Picked faces keep their texture.
   Also save textured STL   saves an .stl next to the STEP.

   Under the settings: estimated STEP faces and CAD opening time
   (green = light, orange = heavier, red = heavy).

 [6.3] PRESETS
   Faceted rock 5 mm (random)          Pyramids 5 mm at 20 deg
   Rough cover 6 mm (random, outside)  Clean pyramids for CAD
   Pyramids 4 mm (regular)             Stone grit 3 mm
                                       Grooves 3 mm
   Brick wall 5 mm (natural)           Brick wall 5 mm (regular)

 [6.4] PREVIEW WINDOW
   Shows the selected file (or the first one) with the texture.
     Drag = rotate     Wheel = zoom     Double-click = reset view
   The first preview of a file prepares the working mesh (seconds; a
   few minutes for million-triangle files). After that each change
   updates in 1 - 3 s (up to ~10 s for big parts with Clean edges /
   Keep holes). A new Size or Pattern may need a new mesh once.

 [6.5] PICK FACES - choose exactly which surfaces get the texture
   1. Texture on = "Picked faces" (or "Pick faces..." in the preview).
   2. The plain part appears within seconds. Dark lines show where each
      face ends.
   3. Choose a tool in the row above the part ("Click:"):
        Whole face  click a face to pick it (orange); click again to
                    remove it. Drag rotates.
        Paint       brush ANY area, also a small part of a big face:
                    click or drag with the LEFT mouse button.
        Erase       brush away painted or picked areas (left button).
      Brush         radius of the paint / erase brush, 0.5 - 25 mm.
      While painting or erasing, the RIGHT mouse button rotates the part.
      Undo takes back the last click or stroke, Clear removes all picks.
      Tools can be mixed: e.g. pick a whole face, then erase a corner.
      Paint areas at least about one Size wide - a pyramid / stone needs
      room. With Clean edges on, the texture also fades out towards the
      border of a painted area, so a narrow band stays almost smooth.
   4. Click "Pick faces..." again to see the texture (the picked area is
      prepared first - seconds for most parts).
   A "face" is an area bounded by sharp edges (over 30 deg) or tight
   rounds (under R 5 mm), like a face in CAD. Narrow fillet strips join
   the face next to them. A smooth organic part with only big rounds is
   one face - use Paint for a smaller area.
   * Your pick wins: picked holes, slots and tight rounds get the texture
     even with "Keep holes" / "Keep tight rounds" on.
   * With Clean edges on, the texture also fades out at the border of the
     picked area (no step between picked and unpicked faces).
   * Unpicked faces keep the part's OWN triangles - only the picked area
     is remeshed for the texture. Plain faces are exactly the original
     surface (no ripples); curved plain faces get extra points on the
     true round, so they look smoother than in the original file - also
     rounds made of long strips from rim to rim (typical of CAD exports,
     e.g. a bore), while sharp edges stay sharp and flat faces stay flat.
   * Picks are kept per file until the app is closed (max 300 whole
     faces and 4000 brush points per file).

 [6.6] GOOD TO KNOW
   * Where the texture would cross itself (tight inner corners, tiny
     hooks), it is kept smooth in small spots - log: "texture crossed
     itself in N place(s)". These spots are not shown in the preview.
   * In narrow gaps and inner corners the height is limited to 40 % of
     the distance to the opposite wall, so the texture fades out there.
   * On very small triangles the height is limited to 0.8 x the shortest
     edge (no spikes).
   * With Clean edges / Keep holes, flat faces are made exactly flat
     again; expect about 1.5 - 2.5 x more STEP faces (see the preview).
   * Holes are written as fine flat facets, not true cylinders. For a
     true cylinder, re-drill the hole in CAD.
   * Big files are prepared on up to 8 processor cores (within the RAM
     limit). A 2.7-million-triangle part takes about 3 - 4 minutes to
     Generate.


=========================================================================
[8]  RESULTS, THE LOG AND THE ESTIMATES
=========================================================================

 STATUS COLUMN
   clean solid       closed, valid solid; holes preserved; all checks
                     passed - ready to use.
   solid, see notes  saved as a solid; read the NOTE lines in the log
                     (e.g. CAD-kernel check skipped for RAM, Dimension
                     check found a difference, overlapping bodies).
   failed            nothing was saved; the log says why.

 LOG    Every step, every repair, the real maximum deviation, the peak
        RAM. Lines starting with NOTE need your attention.

 ESTIMATES
   Est. time      from the triangle count and the settings.
   Opens in CAD   from the expected face count (measured with the
                  OpenCASCADE kernel on a typical PC). After converting
                  it shows the real result ("measured").
   Both are guides: another PC or CAD program can differ 2x or more.
   Rule of thumb:  under ~25k faces    seconds - 1 min   comfortable
                   25k - 60k faces     1 - 4 min         usable
                   over ~100k faces    15+ min           too heavy


=========================================================================
[9]  WHICH SETTINGS FOR WHICH PART
=========================================================================

 Part                               Settings
 ---------------------------------  ------------------------------------
 CAD-made part (bracket, housing)   Triangles, Exact (default)
 ... that you want to edit in CAD   Adaptive medium (exact holes)
 ... only round holes must be exact Triangles + Clean round holes
 Surface body CAD cannot knit       Surface STEP -> one solid STEP
 STL exported from loose surfaces   Triangles + Make ONE solid
 Scan, organic shape, sculpture     Triangles + Light - max 30 000
 Spring, helix, gyroid, lattice     Triangles, Draft (+ Light if heavy)
 OpenSCAD model                     Export .csg, OpenSCAD action
 Textured part for CAD              Facets pattern, Clean edges 1-2 mm,
                                    Keep holes on
 Textured part for 3D printing      any pattern, "Also save textured STL"
 Texture on a few faces only        Texture on = Picked faces


=========================================================================
[10]  TROUBLESHOOTING / FAQ
=========================================================================

 The app does not start.
   Copy the WHOLE Facetwright folder and keep it at a short path (e.g.
   D:\Facetwright, Desktop, USB root). Windows has a 260-character path
   limit; very deep folders can break the app.

 I cannot drag files into the window.
   Dragging is switched off. Click the dashed box to add files.

 Status "failed".
   Read the last lines of the log. Make sure "Repair mesh" is on. For a
   texture, the input must be a closed body.

 My CAD says "surfaces, not a solid" / "cannot knit".
   Export the surfaces as STEP and use "Surface STEP -> one solid STEP"
   (see [5]). From an STL: Convert STL -> STEP with "Make ONE solid" on.

 The holes in my STEP are polygons, not round.
   Turn on "Clean round holes" (or use Adaptive). See [4].

 The STEP opens very slowly / freezes my CAD program.
   Too many faces. Use Light for CAD (30 000), Adaptive coarse, or a
   lower Quality. For textures: bigger Size, Facets pattern, Clean edges
   off. Check "Opens in CAD" before converting.

 My CAD program opens the STEP as SURFACES, not as a solid body.
   The app now checks this itself: if the CAD kernel reads the result as
   loose surfaces, it writes it again in the simplest form (every
   triangle its own face); if that is still not a solid, NOTHING is
   saved and the log says why (status "failed") - usually a mesh that
   crosses itself. Then: Repair on, a lower Quality, or Light for CAD.
   Also check the notes of a "solid, see notes" result:
   * "CAD-kernel check skipped" - the file was too big to check within
     the RAM limit. Very big faceted files (over ~150 000 faces) are
     often imported as surfaces by CAD programs: use Light for CAD.
   * "self-intersection(s) remain" - the mesh crosses itself; some CAD
     programs refuse such a solid.
   Edges shorter than 0.0002 mm and needle triangles thinner than that
   (CAD programs cannot sew them) are removed automatically with Repair
   on.

 The part is tiny in CAD.
   The STL was exported in metres or centimetres. Export it in mm.

 Separate pieces overlap in CAD.
   Bodies that overlap in the STL stay separate solids (no union). Use
   Combine / Union bodies in CAD.

 The texture is missing on a hole / slot / fillet.
   "Keep holes and slots smooth" or "Keep tight rounds smooth" is on.
   Turn it off, or use Picked faces and pick that face - a pick wins.

 Small smooth spots in the texture.
   The texture would have crossed itself there (tight corners, narrow
   gaps) - it is kept smooth so the solid stays valid. See [6.6].

 The preview stays on "Preparing...".
   Very big files need a few minutes the first time. If it says why it
   stopped, read it; close and reopen the preview to retry.

 "name (1).step" appeared instead of "name.step".
   The original was open in a CAD program, so it could not be replaced.

 Generate takes long.
   Big CAD exports (millions of triangles) take several minutes; the
   progress bar and log keep moving. Cancel is always safe.


=========================================================================
[11]  MOVING TO ANOTHER COMPUTER, REMOVING THE APP
=========================================================================

 Copy the whole "Facetwright" folder (USB stick, network share, zip...).
 Nothing needs to be installed. Windows 10 / 11, 64-bit.
 To remove: delete the folder. That's all. (If you made a desktop
 shortcut, delete it too - it is the only thing outside the folder.)


=========================================================================
[12]  PRIVACY AND SECURITY
=========================================================================

 * 100 % offline. No network code, no internet libraries (no SSL). It
   never downloads, updates or reports anything.
 * Nothing is written outside the folder except the files you ask for.
   Settings are not saved. Temporary files go to "_session" inside the
   folder and are deleted when you close the app (or at the next start
   after a crash). If the folder is read-only, the Windows temp folder
   is used and cleaned the same way.
 * No registry entries. The file chooser is the app's own on purpose -
   the Windows dialog remembers recent folders in the registry; this one
   remembers nothing.
 * The STEP contains no user name, computer name or path - only the part
   name.
 * Input files are checked (size, structure, invalid numbers) before
   anything else reads them. Saved data files are read with embedded
   code switched off. OpenSCAD files are parsed, never executed.
 * The heavy work runs in separate processes with a clean environment
   and a hard memory limit. A STEP is saved only after it was verified.
 * Drag & drop is switched off everywhere in the window.

 What the app CANNOT prevent: Windows itself notes that a program ran
 (Prefetch, "recently run" lists, antivirus logs). These say only that
 python/pythonw ran, not which files you converted. Only an
 administrator can clean them.
 Optional extra lock-down (admin): block runtime\bin\python.exe and
 pythonw.exe in Windows Firewall.


=========================================================================
[13]  WHAT IS INSIDE THE FOLDER
=========================================================================

 Facetwright.cmd  launcher - starts the app with the bundled, digitally
                  signed Python. Plain text: open it in Notepad to see
                  what it does.
 app\             the application (plain, readable Python source)
 runtime\         trimmed FreeCAD 1.1 engine (OpenCASCADE), its Python
                  3.11 and Qt. FreeCAD is LGPL open source
                  (www.freecad.org).
 README.txt       this manual
 README.md        short description (GitHub page)
 LICENSE          Facetwright's licence (MIT) - for the app and launcher
 THIRD-PARTY-NOTICES.txt
                  the components inside runtime\ and their licences
                  (LGPL, Apache, BSD, ...)

 For developers: a new action = a class in the ACTIONS list in
 app\stl2step_gui.py plus its worker script in app\.


=========================================================================
[14]  VERSION HISTORY
=========================================================================

 1.0  STL -> solid STEP: repair, lossless flat-face merging, before /
      after checks (closed solid, volume, holes stay holes).
 1.1  Window with actions, output names, output folder.
 1.2  Quality and RAM sliders, CAD-kernel check, security hardening.
 1.3  Robustness: overlapping / touching bodies, cavities, slivers,
      self-intersections, locked output files.
 1.4  Light for CAD (face limit).
 1.5  Time estimates, Adaptive surfaces, OpenSCAD (.csg) import.
 1.6  Adaptive robustness (very big meshes, tolerance max 1 % of size),
      unit warning for tiny parts.
 1.7  Accuracy checked against the original STL; deviation measured
      inside triangles too.
 1.8  Optional Dimension check.
 1.9  Surface texture generator with live 3D preview and presets.
 2.0  Pick faces, Randomness (pyramids -> faceted rock), patterns
      reduced to Facets / Stone grit / Grooves, Keep holes smooth, Clean
      edges, Keep tight rounds smooth, texture fades in inner corners,
      exact flat faces.
 2.1  Much faster on big CAD exports (Body46, 2.7M triangles: pick view
      ~40 s, preview ~1 min instead of 8+ min). Safety net where the
      texture would cross itself. Picked faces end exactly at the part's
      edges, face borders shown. Preview can no longer hang.
      Picked holes / slots / tight rounds now get the texture. Drag &
      drop removed (click the dashed box). Smoother plain surfaces:
      points go onto the true round, small rounded edges keep their
      shape, big plain parts kept near ~40 000 STEP faces. Input files
      with flat slivers no longer break the STEP. This manual rewritten.
 2.2  Pick faces: Paint and Erase brush (any area, also part of a big
      face), Undo, Clear. Picked faces: only the picked area is remeshed
      - unpicked faces keep the part's own surface exactly (no more
      slightly rippled plain faces) and their rounds get finer, truly
      round points. Converter: a result the CAD kernel reads as surfaces
      is written again in the simplest form or not saved at all (no more
      "solid" files that open as surfaces); edges and needle triangles
      below CAD tolerance are removed; clear notes for very big files.
 2.3  New pattern: Brick wall (crisp joints cut into the mesh). Fixed
      broken degree / dot signs in the window text.
 2.4  Preview drawn about 7x faster (smooth turning even on big parts).
      Painting: about 0.5 s per stroke on big parts, no longer slower
      with every stroke; only the brush outline is refined. Window text
      in plain letters only.
 2.5  Brick wall: Randomness gives a natural, hand-laid look; presets
      "Brick wall 5 mm (natural)" and "(regular)".
 2.6  Smoother untextured surfaces: rounds whose triangles all touch a
      sharp rim (bores, fillets from CAD exports) are now rounded too,
      and big parts get smoothed as well (before: skipped over 40 000
      faces).
 2.7  Surface STEP -> one solid STEP (exact joining in the CAD kernel,
      mesh joining / rebuild as fallback). Make ONE solid for STLs made
      of loose surfaces or overlapping bodies. Clean round holes: holes
      become true cylinders. STLs made of loose surface patches are
      sewn along their seams before the repair.
      The app is now called Facetwright (before: Mesh Tools).

=========================================================================
