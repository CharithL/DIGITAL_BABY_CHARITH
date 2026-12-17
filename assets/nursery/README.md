# CHARITH in Blender

[Open the editable scene](CHARITH.blend) in Blender 4.3 or later. The file contains the
camera, lights, model, three packed image textures and a reference pose with the duck.
Press F12 for a Cycles render. Enable viewport overlays to see the individual pivots.

![Browser view of CHARITH holding the duck](preview.png)

The screenshot shows the browser renderer replaying a recorded nursery turn. To talk and
play, follow [the live nursery guide](../../docs/face3d.md). The browser loads the GLB and
creates the interactive toys from the configured world. The initial pose and the placement
of the toys depend on that session. Running the Python nursery does not require Blender.

## Editing the model

The head, eyes, arm segments, palms and fingers have individual pivots. The browser
solves the elbows from the shoulder and hand positions. Select **Face** in the Outliner
and use **Object Data Properties → Shape Keys** to preview **Blink**, **Babble**,
**Round** and **Binding**. These controls have values from zero to one.

The model uses photo textures generated from the concept image. The room uses a
camera-matched surface with depth for the wall, shelves, curtains and floor. The view
is designed for a seated caregiver. At large angles the background will distort and
surfaces hidden in the reference image will look approximate.

## Rebuilding the assets

From the repository root with Blender on your path, run

```sh
blender --background --factory-startup --python-exit-code 1 --python assets/nursery/build.py
```

The script reads the packed textures in the supplied Blender file. It recreates the meshes
from the code and writes both outputs under `assets/nursery/generated/`. Manual mesh edits in
the Blender file will not carry over to a procedural rebuild. To use the rebuilt assets,
review the results, then copy `CHARITH.blend` into this directory and `charith.glb` into
`src/charith/baby/face/static/`. The script exports the GLB before adding the Blender-only
toy set, camera pose and Cycles shading adjustments. Keep the node and shape key names
in sync with `baby.js` and run `python -m pytest tests/baby/face -q`.
