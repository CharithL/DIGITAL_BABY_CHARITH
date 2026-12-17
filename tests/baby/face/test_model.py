"""Check the browser-facing contract of the Blender export without Blender or WebGL."""

import json
import struct

from charith.baby.face.server import STATIC


def test_live_avatar():
    with (STATIC / "charith.glb").open("rb") as asset:
        magic, version, size, chunk_size, kind = struct.unpack("<4sIII4s", asset.read(20))
        assert (magic, version, kind) == (b"glTF", 2, b"JSON")
        assert size == asset.seek(0, 2)
        asset.seek(20)
        gltf = json.loads(asset.read(chunk_size))
        binary_length, kind = struct.unpack("<I4s", asset.read(8))
        assert kind == b"BIN\0" and asset.tell() + binary_length == size

    nodes = {node["name"]: node for node in gltf["nodes"]}
    assert {"Charith", "Body", "Head", "Face", "Quilt_and_oak", "Wall_and_furniture"} <= nodes.keys()
    for side in "LR":
        for part in ("Eye", "Upper", "Lower", "Palm", "Thumb", "D0", "D1", "D2", "D3"):
            assert f"{part}_{side}" in nodes
    face = gltf["meshes"][nodes["Face"]["mesh"]]
    keys = face["extras"]["targetNames"]
    assert {"Blink", "Babble", "Round", "Binding"} <= set(keys)
    for primitive in face["primitives"]:
        assert len(primitive["targets"]) == len(keys)
    assert len(gltf["images"]) >= 3
    assert all("bufferView" in image for image in gltf["images"])
