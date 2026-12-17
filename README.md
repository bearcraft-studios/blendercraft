<p align="center"><img src="assets/app-icon/blendercraft-256.png" alt="BlenderCraft" width="128"></p>

BlenderCraft
============

BlenderCraft is Blender rewritten in Rust: the free and open source 3D creation suite, with the same
behaviour, the same .blend files and the same Python API for add-ons.

Based on Blender 5.3.1.

Status
------

Early days: it reads .blend files from Blender 2.80 to 5.3 and draws their meshes in the solid view.

Building
--------

    cargo run --release -p blendercraft -- view FILE.blend

Other commands: `info FILE.blend`, `render FILE.blend --out view.png`,
`bench FILE.blend --blender PATH/TO/blender`.

License
-------

BlenderCraft as a whole is licensed under the GNU General Public License, Version 3 or later.
Files ported from Blender keep their notices. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

"Blender" is a trademark of the Blender Foundation. BlenderCraft is not made or endorsed by the
Blender Foundation.
