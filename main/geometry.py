"""OpenCV projection, mesh preparation, differentiable rendering and signed distances."""

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn.functional as fn


def prepare_mesh(path):
    import trimesh
    loaded = trimesh.load(path, force="mesh", process=False)
    # Weld by position only. Texture seams duplicate vertices, which would make
    # split() treat each UV chart as a separate part and keep just one face.
    mesh = trimesh.Trimesh(loaded.vertices, loaded.faces, process=False)
    mesh.merge_vertices()
    mesh = max(mesh.split(only_watertight=False), key=lambda m: m.area)
    mesh.remove_unreferenced_vertices()
    mesh.fix_normals()
    if not mesh.is_volume:
        trimesh.repair.fill_holes(mesh)

    def submission_mesh(candidate):
        if len(candidate.faces) > 10000:
            candidate = candidate.simplify_quadric_decimation(face_count=10000)
        candidate.fix_normals()
        if candidate.is_volume and len(candidate.faces) <= 10000 and len(candidate.vertices) <= 30000:
            return candidate
        return None

    if mesh.is_volume:
        candidate = submission_mesh(mesh.copy())
        if candidate is not None:
            return candidate

    # Try coarser closed surfaces if simplification opens holes.
    extent = mesh.extents.max()
    for resolution in (96, 88, 80, 72, 64, 56, 48, 40, 32):
        grid = mesh.voxelized(extent / resolution).fill()
        surface = grid.marching_cubes.copy()
        surface.apply_transform(grid.transform)
        candidate = submission_mesh(surface)
        if candidate is not None:
            return candidate
    raise ValueError("Could not produce a closed object mesh within course limits")


class DistanceField:
    def __init__(self, mesh, resolution, device):
        import trimesh
        # Distances in canonical mesh units. Trimesh uses positive inside.
        low, high = mesh.bounds
        margin = np.linalg.norm(high-low)*0.25
        low, high = low-margin, high+margin
        axes = [np.linspace(l,h,resolution) for l,h in zip(low,high)]
        xyz = np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1).reshape(-1,3)
        values = np.concatenate([-trimesh.proximity.signed_distance(mesh, chunk)
                                 for chunk in np.array_split(xyz, max(1,len(xyz)//512))])
        field = values.reshape((resolution,)*3).transpose(2,1,0).copy()
        self.volume = torch.as_tensor(field, dtype=torch.float32, device=device)[None,None]
        self.low, self.high = [torch.as_tensor(v, device=device,dtype=torch.float32) for v in (low, high)]

    def __call__(self, hand, rotation, translation, scale):
        canonical = ((hand-translation[:,None]) @ rotation)/scale
        clipped = canonical.clamp(self.low,self.high)
        q = 2*(clipped-self.low)/(self.high-self.low)-1
        dist = fn.grid_sample(self.volume, q.reshape(1,1,1,-1,3), align_corners=True,
                              padding_mode="border").reshape(hand.shape[:2])
        return (dist + (canonical-clipped).norm(dim=-1))*scale


from depth_calibration import depth_folder


class Observations:
    def __init__(self, work, count, width):
        import cv2
        K = np.load(work/"K.npy")
        masks, depths, gaps = [], [], []
        for i in range(count):
            src = work/f"video_segmentation/masks/frame_{i:06d}_masks"
            pair = [cv2.imread(str(src/(label+".png")), cv2.IMREAD_GRAYSCALE)
                    for label in ("object","right_hand_0")]
            depth = np.load(depth_folder(work)/f"{i:06d}.npy")
            if any(m is None or m.shape != depth.shape for m in pair):
                raise ValueError(f"RGB/mask/depth mismatch at {i}")
            h,w = depth.shape
            size = (width, max(8, round(h*width/w/8)*8))
            pair = np.stack([cv2.resize(m,size,interpolation=cv2.INTER_NEAREST)>0 for m in pair])
            masks.append(pair)
            depths.append(cv2.resize(depth,size,interpolation=cv2.INTER_NEAREST))
            gaps.append(distance_transform_edt(~pair[0]) if pair[0].any() else np.full(pair[0].shape,np.inf))
        self.masks = torch.tensor(np.stack(masks))
        self.depth = torch.tensor(np.stack(depths))
        self.gap = torch.tensor(np.stack(gaps),dtype=torch.float32)
        self.K = np.diag([size[0]/w,size[1]/h,1]) @ K
        self.shape = size[::-1]


class Renderer:
    def __init__(self, observations, device):
        import nvdiffrast.torch as dr
        self.dr = dr
        self.ctx = dr.RasterizeCudaContext(device=device)
        self.K = torch.tensor(observations.K,dtype=torch.float32,device=device)
        self.h, self.w = observations.shape

    def pixels(self, vertices):
        uvw = vertices @ self.K.T
        return uvw[...,:2]/uvw[...,2:].clamp_min(1e-4)

    def __call__(self, vertices, faces):
        uvw = vertices @ self.K.T
        x,y,z = uvw.unbind(-1)
        near, far = 0.001, 100.
        clip = torch.stack((2*(x+0.5*z)/self.w-z, 2*(y+0.5*z)/self.h-z,
                            ((far+near)*z-2*near*far)/(far-near),z),dim=-1).contiguous()
        dr = self.dr
        rast,_ = dr.rasterize(self.ctx,clip,faces,resolution=[self.h,self.w])
        mask = (rast[...,3:4]>0).float()
        alpha = dr.antialias(mask,rast,clip,faces)[...,0].clamp(0,1)
        depth,_ = dr.interpolate(z.contiguous()[...,None].contiguous(),rast,faces)
        return alpha,depth[...,0]


def observed_loss(alpha, z, target, other, depth, region=None):
    valid = ~other | target
    if region is not None:
        valid = valid & region
    dims = (1,2)
    overlap = (alpha*target*valid).sum(dims)
    union = ((alpha+target.float()-alpha*target)*valid).sum(dims)
    mask_error = (1-(overlap+.001)/(union+.001))*target.any(dim=dims)
    inside = valid & target & (z>0) & (depth>0)
    residual = fn.smooth_l1_loss(z,depth,reduction="none",beta=0.015)
    depth_error = (residual*inside).sum(dims)/inside.sum(dims).clamp_min(1)
    return mask_error,depth_error
