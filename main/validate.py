"""Check a course-format JSON/GLB pair without loading a GPU model."""
import json
from pathlib import Path
import struct

import numpy as np


def check_pair(json_path, glb_path, name, count):
    data = json.loads(json_path.read_text())
    if (data["format_version"], data["video_id"], data["num_frames"]) != ("1.0", name, count):
        raise ValueError(f"{name}: incorrect video header")
    mano, obj = data["mano"], data["object"]
    def array(mapping, key, shape):
        a = np.asarray(mapping[key], dtype=float)
        if a.shape != shape or not np.isfinite(a).all():
            raise ValueError(f"{name}: {key} requires finite {shape}, got {a.shape}")
        return a
    K = array(data, "intrinsics", (3,3))
    if min(K[0,0], K[1,1]) <= 0 or not np.allclose(K[2], [0,0,1]):
        raise ValueError("Invalid camera calibration")
    array(mano, "pose", (count,48))
    array(mano, "betas", (10,))
    array(mano, "vertices", (count,778,3))
    array(mano, "joints", (count,16,3))
    array(mano, "transl", (count,3))
    array(obj, "transl", (count,3))
    rows = array(obj, "rot6d", (count,6)).reshape(count,2,3)
    if not np.allclose(rows @ rows.transpose(0,2,1),np.eye(2),atol=4e-5):
        raise ValueError("Exported rotation rows must be orthonormal")
    if obj["mesh"] != name+".glb":
        raise ValueError("Wrong object.mesh reference")
    blob = glb_path.read_bytes()
    magic, version, total, length, kind = struct.unpack_from("<4sIII4s",blob)
    if (magic, version, total, kind) != (b"glTF",2,len(blob),b"JSON") or total>50_000_000:
        raise ValueError("Invalid binary glTF header or size")
    meta = json.loads(blob[20:20+length])
    if any("uri" in b for b in meta["buffers"]+meta.get("images",[])):
        raise ValueError("GLB must be self-contained")
    prims = [p for mesh in meta["meshes"] for p in mesh["primitives"]]
    if len(prims)!=1 or prims[0].get("mode",4)!=4:
        raise ValueError("GLB must contain a single triangle mesh")
    p = prims[0]
    pos = meta["accessors"][p["attributes"]["POSITION"]]
    indices = meta["accessors"][p["indices"]]
    if pos["count"]>30000 or indices["count"]>30000 or indices["count"]%3:
        raise ValueError("Too many vertices/faces or incomplete triangles")
    if not .01 <= np.linalg.norm(np.subtract(pos["max"],pos["min"])) <= 1.:
        raise ValueError("GLB size is outside the metric bounds")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result",type=Path)
    parser.add_argument("--frames",type=int,required=True)
    args = parser.parse_args()
    check_pair(args.result,args.result.with_suffix(".glb"),args.result.stem,args.frames)
    print("JSON/GLB format check passed")
