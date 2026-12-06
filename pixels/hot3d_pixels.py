"""Paired image perturbation of a pretrained landmark model on one real HOT3D sequence.

Usage: python hot3d_pixels.py --sequence /path/to/P0002_273c2819 --model /path/to/MediaPipePyTorch --hot3d /path/to/hot3d --output pixel_results
The model checkout supplies blazehand_landmark.pth, blazehand_landmark.py and blazebase.py.
The HOT3D checkout supplies hot3d/data_loaders/umetrack_layer.py.
Dependencies: numpy, scipy, Pillow and torch. OpenCV is optional for this crop-only use.
No detector is tested. The reference geometry supplies an oriented crop which is frozen
for all conditions. All reference errors are 2D distances to projected marker-model fits.
"""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import struct
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

VRS_HASH = "0cb4c2d9c6923dbc92b09dfb6820a2fe8471491b"
NET_HASH = "1f7282256f02caa3d00c7779bb4fec011e6d3073"
MP = [0, 4, 8, 12, 16, 20]
UME = [5, 0, 1, 2, 3, 4]
LANDMARKS = ("wrist", "thumb_tip", "index_tip", "middle_tip", "ring_tip", "little_tip")
CONDITIONS = ("unaltered", "palm_mask", "background_mask")
SIZE = 256
MASK = 64


def verify_file(path, expected):
    payload = path.read_bytes()
    blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
    if blob != expected:
        raise ValueError(f"Unexpected file {path}: {blob}")
    return payload


def read_frames(path):
    payload = verify_file(path, VRS_HASH)
    assert payload[:8] == b"VisionRe"
    position, header_size = struct.unpack_from("<II", payload, 16)
    record = struct.Struct("<IIiIdHBBI")
    assert header_size == record.size
    while position < len(payload):
        size, _, sensor, _, stamp, instance, kind, compression, _ = record.unpack_from(payload, position)
        assert size >= header_size
        source = payload[position + header_size:position + size]
        position += size
        if sensor != 1201 or kind != 3:
            continue
        assert compression == 0
        start = source.index(b"\xff\xd8\xff")
        assert source.endswith(b"\xff\xd9")
        image = Image.open(io.BytesIO(source[start:])).convert("L")
        assert image.size == (1280, 1024)
        yield round(stamp * 1e9), f"1201-{instance}", image


def transform(translation, quaternion):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
    mat[:3, 3] = translation
    return mat


def project(points_world, camera_world, camera):
    coords = (points_world - camera_world[:3, 3]) @ camera_world[:3, :3]
    if np.any(coords[:, 2] <= 0):
        raise ValueError("Reference behind camera")
    xy = coords[:, :2] / coords[:, 2:]
    radial_norm = np.linalg.norm(xy, axis=1)
    theta = np.arctan(radial_norm)
    fx, fy, cx, cy, *extra = camera["projectionParams"]
    k = extra[:6]
    pow_terms = sum(a * theta ** (2 * (j + 1)) for j, a in enumerate(k))
    angular = xy * ((1 + pow_terms) * theta / np.maximum(radial_norm, 1e-15))[:, None]
    radius_sq = np.square(angular).sum(1)
    p = np.array(extra[6:8])
    tangential = 2 * angular * (angular @ p)[:, None] + radius_sq[:, None] * p
    s0, s1, s2, s3 = extra[8:]
    prism = np.column_stack([s0*radius_sq + s1*radius_sq**2, s2*radius_sq + s3*radius_sq**2])
    return (angular + tangential + prism) * [fx, fy] + [cx, cy]


def reference_points(pose, hand_id, subject, layer):
    w = pose["wrist_xform"]
    matrix = transform(w["t_xyz"], w["q_wxyz"])
    if hand_id == 1:
        matrix[:, 0] *= -1
    tensor = lambda k: torch.as_tensor(subject[k], dtype=torch.float64)
    inds = torch.tensor(subject["landmark_rest_bone_indices"]).long()
    weights = tensor("landmark_rest_bone_weights")
    skin = layer.get_skinning_weights(inds[None], weights[None], 17).double()
    return layer.skin_points(
        tensor("joint_rest_positions") / 1000, tensor("joint_rotation_axes"),
        skin, torch.tensor(pose["joint_angles"], dtype=torch.float64),
        tensor("landmark_rest_positions") / 1000, torch.as_tensor(matrix),
    ).numpy()


def aligned_crop(image, xy, box):
    # Anatomical direction fixes the rotation, box size fixes scale. These are oracle inputs.
    up = xy[11] - xy[5]                   # wrist to middle-finger proximal joint
    up /= np.linalg.norm(up)
    right = np.array([-up[1], up[0]])
    down = -up
    center = np.array([(box[0] + box[2])/2, (box[1] + box[3])/2])
    width = 1.70 * max(box[2] - box[0], box[3] - box[1])
    mat = np.column_stack([right, down]) * width / SIZE
    origin = center - mat @ np.array([SIZE/2, SIZE/2])
    aff = np.column_stack([mat, origin])
    crop = image.transform((SIZE,SIZE), Image.Transform.AFFINE, aff.flatten(), Image.Resampling.BILINEAR)
    ref = (xy - origin) @ np.linalg.inv(mat).T
    return np.asarray(crop).copy(), ref


def mask_at(crop, x, y, fill):
    patch = crop.copy()
    x = round(x - MASK/2)
    y = round(y - MASK/2)
    assert x >= 0 and y >= 0 and max(x,y) + MASK <= SIZE
    patch[y:y + MASK, x:x + MASK] = fill
    return patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ["sequence", "model", "hot3d", "output"]:
        parser.add_argument("--"+argument, type=Path, required=True)
    parser.add_argument("--diagnostic-image",action="store_true",help="Also save an annotated first crop for local inspection.")
    args = parser.parse_args()
    run(args.sequence, args.model, args.hot3d, args.output, args.diagnostic_image)


def run(seq, model_dir, hot_dir, out, diagnostic_image=False):
    out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(model_dir))
    hot_layer = hot_dir / "hot3d" / "data_loaders" / "umetrack_layer.py"
    if not hot_layer.exists():
        hot_layer = hot_dir / "umetrack_layer.py"
    layerspec = importlib.util.spec_from_file_location("umetrack_layer", hot_layer)
    layer = importlib.util.module_from_spec(layerspec)
    layerspec.loader.exec_module(layer)
    # Here upstream uses OpenCV only for its optional detector/cropping wrapper.
    # Our locked crop is implemented with Pillow, so inference can also run without cv2.
    if importlib.util.find_spec("cv2") is None:
        sys.modules["cv2"] = types.ModuleType("cv2")
    from blazehand_landmark import BlazeHandLandmark
    torch.set_num_threads(2)
    verify_file(model_dir/"blazehand_landmark.pth", NET_HASH)
    net = BlazeHandLandmark()
    net.load_state_dict(torch.load(model_dir/"blazehand_landmark.pth", map_location="cpu",weights_only=True))
    net.eval()
    cams = {a["stream_id"]:a for a in json.loads((seq/"camera_models.json").read_text())}
    subject = json.loads((seq/"umetrack_hand_user_profile.json").read_text())["hand_model"]
    rows = [json.loads(l) for l in (seq/"umetrack_hand_pose_trajectory.jsonl").read_text().splitlines()]
    poses = {a["timestamp_ns"]:a["hand_poses"] for a in rows}
    devices = {}
    for a in csv.DictReader((seq/"headset_trajectory.csv").read_text().splitlines()):
        pos = [float(a[f"t_wo_{c}[m]"]) for c in "xyz"]
        quat = [float(a[f"q_wo_{c}"]) for c in "wxyz"]
        devices[int(a["timestamp[ns]"])] = transform(pos,quat)
    boxes = {(int(a["timestamp[ns]"]), a["stream_id"],int(a["hand_index"])):a
             for a in csv.DictReader((seq/"box2d_hands.csv").read_text().splitlines())}
    results = []
    landmark_errors = []
    diagnostics=[]
    with torch.inference_mode():
        for ts, cam_id, image in read_frames(seq/"recording.vrs"):
            # CSV time labels are rounded to integer ns, max permitted difference is one ns.
            t = min(poses, key=lambda v:abs(v-ts))
            assert abs(t-ts) <= 1
            cam = cams[cam_id]
            mount = cam["T_Device_Camera"]
            cam_world = devices[t] @ transform(mount["translation_xyz"],mount["quaternion_wxyz"])
            for hid, pose in poses[t].items():
                h = int(hid)
                row = boxes[(t,cam_id,h)]
                box = [float(row[c]) for c in ("x_min[pixel]","y_min[pixel]","x_max[pixel]","y_max[pixel]")]
                xyz = reference_points(pose,h,subject,layer)
                xy = project(xyz,cam_world,cam)
                crop, ref = aligned_crop(image,xy,box)
                # Anatomically designated palm centre in the source model. Same grey in both masks.
                fill = int(np.median(crop))
                palm = mask_at(crop,*ref[20],fill)
                # Choose the corner furthest from all 21 reference landmarks, deterministic and model-free.
                bg_centres = np.array([[32,32],[32,224],[224,32],[224,224]])
                distances = np.max(abs(bg_centres[:,None]-ref[None]),axis=2).min(1)
                ix = distances.argmax()
                assert distances[ix] > MASK/2
                bg = mask_at(crop,*bg_centres[ix],fill)
                images = np.stack([crop,palm,bg]).astype(np.float32)/255
                x = torch.from_numpy(images).unsqueeze(1).repeat(1,3,1,1)
                flag,_,pred = net(x)
                pred = pred.numpy()*SIZE
                # Distal tips and wrist have direct anatomical counterparts in both skeletons.
                for j,cond in enumerate(CONDITIONS):
                    err = np.linalg.norm(pred[j,MP,:2]-ref[UME],axis=1)
                    for landmark, distance in zip(LANDMARKS, err, strict=True):
                        landmark_errors.append(dict(time_ns=t, stream=cam_id, hand=h,
                            condition=cond, landmark=landmark, error_crop_px=float(distance)))
                    norm = np.linalg.norm(ref[5] - ref[11]) # wrist to middle knuckle in same view
                    results.append(dict(time_ns=t,stream=cam_id,hand=h,condition=cond,
                       hand_score=float(flag[j]),mean_six_error_pct=100*float(err.mean())/norm,
                       mean_six_error_crop_px=float(err.mean()),wrist_error_crop_px=float(err[0]),
                       n_reference_joints_in_box=int(np.sum(np.all((xy >= box[:2]) & (xy<=box[2:]),axis=1)))))
                if diagnostic_image and not diagnostics:
                    diagnostics.append((crop,palm,bg,ref,pred))
    assert len(results) == 180
    assert len({(r["time_ns"], r["stream"], r["hand"]) for r in results}) == 60
    assert len({r["time_ns"] for r in results}) == 15
    assert all(r["n_reference_joints_in_box"] == 21 for r in results)
    dest=out/"scores.csv"
    with dest.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    with (out/"landmark_errors.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(landmark_errors[0]))
        w.writeheader()
        w.writerows(landmark_errors)
    print("crops",len(results)//3,"timestamps",len(set(r["time_ns"] for r in results)))
    for cond in CONDITIONS:
        rows=[r for r in results if r["condition"]==cond]
        print(cond,"median normalized distance, crop-px, score",*[round(float(np.median([r[k] for r in rows])),3)
            for k in ["mean_six_error_pct","mean_six_error_crop_px","hand_score"]],
            "score above 0.5",sum(r["hand_score"]>=0.5 for r in rows))
    print("range of reference landmarks inside supplied box",min(r["n_reference_joints_in_box"] for r in results),
          max(r["n_reference_joints_in_box"] for r in results))
    if diagnostics:
        from PIL import ImageDraw
        crop,palm,bg,ref,pred=diagnostics[0]
        montage=Image.new("RGB",(SIZE*3,SIZE))
        for j,im in enumerate((crop,palm,bg)):
            im=Image.fromarray(im).convert("RGB");dr=ImageDraw.Draw(im)
            for pts,col in [(ref[UME],"lime"),(pred[j,MP,:2],"red")]:
                for xx,yy in pts:dr.ellipse((xx-2,yy-2,xx+2,yy+2),fill=col)
            montage.paste(im,(j*SIZE,0))
        montage.save(out/"diagnostic_local_only.png")


if __name__=="__main__":
    main()

