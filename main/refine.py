"""Refine object and hand pose while preserving HaPTIC hand translation by default."""
import json
import math
import os
from pathlib import Path

import numpy as np
import smplx
import torch
import torch.nn.functional as fn
from pytorch3d.transforms import axis_angle_to_matrix, matrix_to_axis_angle

from geometry import (DistanceField, Observations, Renderer,
                      observed_loss, prepare_mesh)
from smoothing import smooth_rotations, smooth_time

# MANO kinematic order: index, middle, little, ring, thumb. These are skin vertices.
TIPS = [317, 444, 673, 556, 745]


class Fit:
    def __init__(self, root, work, mesh, anchor, count, cfg):
        self.tracks = None
        self.cfg, self.count = cfg, count
        self.device = torch.device("cuda:0")
        self.obs = Observations(work,count,cfg["render_width"])
        self.render = Renderer(self.obs,self.device)
        self.model = smplx.MANO(str(root/"mano_models"),is_rhand=True,use_pca=False,
                                flat_hand_mean=True).eval().to(self.device).requires_grad_(False)
        self.hfaces = self.model.faces_tensor.to(torch.int32).contiguous()
        self.ofaces = torch.tensor(mesh.faces.copy(),dtype=torch.int32,device=self.device)
        self.vertices = self.tensor(mesh.vertices.copy())
        self.field = DistanceField(mesh,cfg["sdf_resolution"],self.device)
        track = np.load(work/"foundationpose.npz")
        poses = track["poses"]
        self.s0 = float(track["scale"])
        if poses.shape != (count,4,4) or not np.isfinite(poses).all() or not self.s0 > 0:
            raise ValueError("Invalid metric trajectory")
        R,t = poses[:,:3,:3],poses[:,:3,3]
        self.R0, self.t0 = self.tensor(R), self.tensor(t)
        init = np.load(work/"hand.npz")
        self.betas = self.tensor(init["betas"]).reshape(1,10)
        self.pose0 = self.tensor(init["pose"]).reshape(count,16,3)
        self.hr0 = axis_angle_to_matrix(self.pose0[:,0])
        self.local0 = axis_angle_to_matrix(self.pose0[:,1:])
        shape = self.betas.expand(count,-1)
        neutral = self.model(betas=shape,global_orient=self.pose0[:,0],
                             hand_pose=self.pose0[:,1:].reshape(count,45)).vertices
        self.ht0 = self.tensor(init["centroid"])-neutral.mean(1)
        sigma = cfg.get("hand_smooth_sigma", 0)
        if sigma > 0:
            self.ht0 = smooth_time(self.ht0, sigma)
            self.hr0 = smooth_rotations(self.hr0, sigma)
            self.local0 = smooth_rotations(self.local0, sigma)
        self.hand_scale = torch.zeros((), device=self.device)
        self.dz = torch.zeros_like(self.ht0[:, :1])
        self.depth_gate = torch.zeros_like(self.dz)
        self.axes = self.flexion_axes()
        self.logscale = self.tensor(0.)
        self.orot, self.ot = torch.zeros_like(self.t0), torch.zeros_like(self.t0)
        self.hrot, self.ht = torch.zeros_like(self.t0), torch.zeros_like(self.t0)
        self.delta = self.tensor(np.zeros((count,5,3)))
        self.selected = torch.zeros_like(self.delta)
        self.candidates = self.selected[:,:,0].bool()

    def tensor(self, x):
        return torch.as_tensor(x,device=self.device,dtype=torch.float32)

    def flexion_axes(self):
        # All rest transforms have identity rotation. Tangent to the palm and
        # perpendicular to each phalanx gives a local hinge; both signs are tested.
        rest = self.model(betas=self.betas)
        joints = rest.joints[0]
        normal = fn.normalize(torch.linalg.cross(joints[1]-joints[0],joints[7]-joints[0]),dim=0)
        chain = joints[1:16].reshape(5,3,3)
        distal = torch.cat([chain[:,1:],rest.vertices[0,TIPS,None,:]],dim=1)
        return fn.normalize(torch.linalg.cross(distal-chain,normal.expand_as(chain)),dim=-1)

    def hand_shift(self):
        ray = self.ht0 / self.ht0[:, 2:].clamp_min(1e-4)
        return self.ht + self.ht0 * self.hand_scale + ray * self.depth_gate * self.dz

    def state(self, ids, extra=None):
        scale = self.logscale.exp()*self.s0
        ro = axis_angle_to_matrix(self.orot[ids]) @ self.R0[ids]
        to = self.t0[ids]+self.ot[ids]
        rh = axis_angle_to_matrix(self.hrot[ids]) @ self.hr0[ids]
        th = self.ht0[ids]+self.hand_shift()[ids]
        correction = self.delta[ids]*self.selected[ids]
        if extra is not None:
            correction = correction + extra
        add = axis_angle_to_matrix((correction[...,None]*self.axes).reshape(-1,15,3))
        local = self.local0[ids] @ add
        global_pose = matrix_to_axis_angle(rh)
        local_pose = matrix_to_axis_angle(local).flatten(1)
        hand = self.model(betas=self.betas.expand(len(ids),-1),global_orient=global_pose,
                          hand_pose=local_pose,transl=th)
        obj = (scale*self.vertices) @ ro.transpose(-1,-2)+to[:,None]
        return hand, obj, ro, to, rh, th, scale, torch.cat([global_pose,local_pose],1)

    def chunks(self):
        for start in range(0,self.count,self.cfg["batch"]):
            yield torch.arange(start,min(start+self.cfg["batch"],self.count),device=self.device)

    def region(self, uv, active):
        y,x = torch.meshgrid(torch.arange(self.render.h,device=self.device),
                             torch.arange(self.render.w,device=self.device),indexing="ij")
        radius = max(4.,self.render.w*self.cfg["finger_radius_fraction"])
        dx = x-uv[:,:,0,None,None]
        dy = y-uv[:,:,1,None,None]
        return (((dx.square()+dy.square())<=radius**2)&active[:,:,None,None]).any(1)

    @torch.no_grad()
    def find_candidates(self):
        found = []
        for ids in self.chunks():
            hand,_,ro,to,_,_,sc,_ = self.state(ids)
            tips = hand.vertices[:,TIPS]
            uv = self.render.pixels(tips).round().long()
            x,y = uv.unbind(-1)
            visible = (x>=0)&(y>=0)&(x<self.render.w)&(y<self.render.h)&(tips[:,:,2]>0)
            d2 = self.obs.gap[ids.cpu()[:,None],y.cpu().clamp(0,self.render.h-1),
                              x.cpu().clamp(0,self.render.w-1)].to(self.device)
            d3 = self.field(tips,ro,to,sc).abs()
            found.append(visible & (d2<=self.cfg["candidate_pixels"]) &
                         (d3<=self.cfg["candidate_distance_m"]))
        near = torch.cat(found)
        neighbour = torch.zeros_like(near)
        neighbour[1:] |= near[:-1]
        neighbour[:-1] |= near[1:]
        self.candidates = near & neighbour

    @torch.no_grad()
    def select_hinges(self):
        angle = math.radians(self.cfg["trial_degrees"])
        for ids in self.chunks():
            masks = self.obs.masks[ids.cpu()].to(self.device)
            depth = self.obs.depth[ids.cpu()].to(self.device)
            for f,tip in enumerate(TIPS):
                active = self.candidates[ids,f]
                if not active.any():
                    continue
                def assess(extra, region=None):
                    hand,_,ro,to,_,_,sc,_ = self.state(ids,extra)
                    if region is None:
                        region = self.region(self.render.pixels(hand.vertices[:,[tip]]),active[:,None])
                    a,z = self.render(hand.vertices,self.hfaces)
                    mask,_ = observed_loss(a,z,masks[:,1],masks[:,0],depth,region)
                    d = self.field(hand.vertices,ro,to,sc)
                    return mask,d[:,tip].abs(),d.clamp_max(0).square().mean(1),region
                base_mask,base_gap,base_pen,roi = assess(None)
                best = torch.zeros_like(base_mask)
                chosen = torch.zeros_like(self.selected[ids,f])
                initial = torch.zeros_like(chosen)
                for joint in range(3):
                    for sign in (-1,1):
                        trial = torch.zeros_like(self.delta[ids])
                        trial[:,f,joint] = sign*angle
                        mask,gap,pen,_ = assess(trial,roi)
                        gain = base_mask-mask + self.cfg["contact_weight"]*(base_gap-gap)
                        accept = (
                            active
                            & (mask <= base_mask + self.cfg["finger_mask_tolerance"])
                            & (gap < base_gap)
                            & (pen <= base_pen + 1e-10)
                            & (gain > best)
                        )
                        chosen[accept] = 0
                        initial[accept] = 0
                        chosen[accept,joint] = 1
                        initial[accept,joint] = sign*angle
                        best = torch.where(accept,gain,best)
                self.selected[ids,f] = chosen
                self.delta[ids,f] = initial

        candidates = self.candidates.sum().item()
        selected = self.selected.any(dim=-1).sum().item()
        print(f"Finger-frame pairs: candidates={candidates}, selected={selected}", flush=True)

    def objective(self, stage, ids):
        c = self.cfg
        hand,obj,ro,to,rh,th,sc,_ = self.state(ids)
        masks = self.obs.masks[ids.cpu()].to(self.device)
        depth = self.obs.depth[ids.cpu()].to(self.device)
        loss = self.tensor(0.)
        if stage in ("object","joint"):
            if self.tracks is not None:
                loss = loss + c["tapir_weight"] * self.tracks.loss(ids, ro, to, sc)
            a,z = self.render(obj,self.ofaces)
            lm,ld = observed_loss(a,z,masks[:,0],masks[:,1],depth)
            loss = loss + c["mask_weight"]*lm.sum()+c["depth_weight"]*ld.sum()
        if stage != "object":
            roi = None
            if stage == "finger":
                roi = self.region(self.render.pixels(hand.vertices[:,TIPS]).detach(),
                                  self.selected[ids].bool().any(-1))
            a,z = self.render(hand.vertices,self.hfaces)
            lm,ld = observed_loss(a,z,masks[:,1],masks[:,0],depth,roi)
            loss = loss + c["mask_weight"]*lm.sum()+c["depth_weight"]*ld.sum()
        if stage in ("joint","finger"):
            d = self.field(hand.vertices,ro,to,sc)
            cand = self.candidates[ids]
            contact = (d[:,TIPS].abs()*cand).sum(1)/cand.sum(1).clamp_min(1)
            loss = loss+c["contact_weight"]*contact.sum()+c["penetration_weight"]*d.clamp_max(0).square().mean(1).sum()
            prior = self.hrot[ids] if stage == "joint" else self.delta[ids]*self.selected[ids]
            loss = loss+c["prior_weight"]*prior.square().flatten(1).sum(1).sum()
        # Include the previous frame across chunk boundaries. Every edge counted once.
        curr = ids[ids>0]
        prev = curr-1
        motions = []
        if stage in ("object","joint"):
            motions += [self.t0+self.ot, axis_angle_to_matrix(self.orot) @ self.R0]
        if stage in ("translation","joint"):
            motions.append(self.ht0+self.hand_shift())
        if stage == "joint":
            scale_limit = c.get("hand_scale_limit", 0)
            if scale_limit > 0:
                loss = loss + c["hand_scale_prior"] * (self.hand_scale / scale_limit).square() * len(ids)
            limit = c.get("hand_depth_limit", 0)
            if limit > 0:
                depth_delta = self.depth_gate * self.dz / limit
                loss = loss + c["hand_depth_prior"] * depth_delta[ids].square().sum()
                loss = loss + c["hand_depth_smooth"] * (depth_delta[curr]-depth_delta[prev]).square().sum()
            motions.append(axis_angle_to_matrix(self.hrot) @ self.hr0)
        if stage == "finger":
            motions.append(self.delta*self.selected)
        for value in motions:
            norm = c.get("translation_smooth_unit", 1.0) if value.ndim == 2 and value.shape[-1] == 3 and stage != "finger" else 1.0
            loss = loss + c["time_weight"]*((value[curr]-value[prev])/norm).square().sum()
        return loss/self.count

    def fit(self, *, freeze_hand_translation=False, tracking=None):
        stages = {"object":[self.logscale,self.orot,self.ot],
                  "translation":[self.ht], "joint":[self.hrot,self.ht,self.orot,self.ot],
                  "finger":[self.delta]}
        if freeze_hand_translation:
            del stages['translation']
            stages['joint'] = [self.hrot, self.orot, self.ot]
        for stage,params in stages.items():
            if stage == "joint" and tracking is not None:
                refine_tracks(self, *tracking)
                limit = self.cfg.get("hand_depth_limit", 0)
                if limit > 0:
                    self.find_candidates()
                    self.depth_gate = self.candidates.any(1, keepdim=True).float()
                    params.append(self.dz)
                if self.cfg.get("hand_scale_limit", 0) > 0:
                    params.append(self.hand_scale)
            if stage in ("joint","finger"):
                self.find_candidates()
            if stage == "finger":
                self.select_hinges()
                if not self.selected.any():
                    print("2-C: no local joint passed the mask/contact/penetration trial")
                    continue
            for p in params:
                p.requires_grad_(True)
            optimizer = torch.optim.Adam(params, lr=self.cfg.get("lr_stage", {}).get(stage, self.cfg["lr"]))
            for step in range(self.cfg["steps"][stage]):
                optimizer.zero_grad()
                total = 0.
                for ids in self.chunks():
                    value = self.objective(stage,ids)
                    value.backward()
                    total += float(value.detach())
                if not math.isfinite(total) or any(p.grad is None or not p.grad.isfinite().all() for p in params):
                    raise FloatingPointError(f"{stage} step {step}: invalid loss or gradient")
                optimizer.step()
                if stage == "joint":
                    with torch.no_grad():
                        if self.dz.requires_grad:
                            self.dz.clamp_(-limit, limit)
                        if self.hand_scale.requires_grad:
                            cap = self.cfg["hand_scale_limit"]
                            self.hand_scale.clamp_(-cap, cap)
                if step % 10 == 0:
                    print(stage,step,total,flush=True)
            for p in params:
                p.requires_grad_(False)


@torch.no_grad()
def write_results(root, name, fit, mesh, work, *, dest=None):
    scale = float(fit.logscale.exp()*fit.s0)
    mesh.apply_scale(scale)
    center = fit.tensor(mesh.centroid.copy())
    mesh.apply_translation(-mesh.centroid)
    if not 0.01 <= np.linalg.norm(mesh.extents) <= 1:
        raise ValueError(f"{name}: implausible object size in meters")
    keys = ("pose","transl","vertices","joints","rot6d","object_t")
    arrays = {key:[] for key in keys}
    for ids in fit.chunks():
        hand,_,R,t,_,th,_,pose = fit.state(ids)
        values = (pose,th,hand.vertices,hand.joints[:,:16],R[:,:2].reshape(-1,6),t+(R@center))
        for key,value in zip(keys,values):
            arrays[key].append(value.cpu().numpy())
    def numbers(v):
        return np.asarray(v,dtype=np.float64).round(5).tolist()
    values = {k:numbers(np.concatenate(v)) for k,v in arrays.items()}
    doc = dict(format_version="1.0",video_id=name,num_frames=fit.count,
               intrinsics=numbers(np.load(work/"K.npy")),
               mano={k:values[k] for k in keys[:4]},
               object=dict(mesh=name+".glb",rot6d=values["rot6d"],transl=values["object_t"]))
    doc["mano"]["betas"] = numbers(fit.betas.cpu().numpy()[0])
    dest = root/"results" if dest is None else dest
    dest.mkdir(parents=True, exist_ok=True)
    blob = mesh.export(file_type="glb")
    if len(blob)>50_000_000:
        raise ValueError("GLB exceeds upload limit")
    for ext,data in [("json",json.dumps(doc,separators=(",",":"),allow_nan=False).encode()),("glb",blob)]:
        (dest/f".{name}.{ext}.tmp").write_bytes(data)
    from validate import check_pair
    check_pair(dest/f".{name}.json.tmp", dest/f".{name}.glb.tmp", name, fit.count)
    for ext in ("glb","json"):
        os.replace(dest/f".{name}.{ext}.tmp",dest/f"{name}.{ext}")


def solve(root,name,work,mesh_path,anchor,cfg):
    torch.manual_seed(cfg["seed"])
    mesh = prepare_mesh(mesh_path)
    count = len(list((root/"data"/name/"frames").glob("*.jpg")))
    fit = Fit(root,work,mesh,anchor,count,cfg)
    fit.fit(freeze_hand_translation=True, tracking=(work, mesh))
    if cfg.get("contact_offset"):
        from contact_offset import solve_offset
        offset = solve_offset(fit, TIPS)
        with torch.no_grad():
            fit.ht += offset
    if cfg.get("depenetration"):
        from contact_offset import resolve_penetration
        shift = resolve_penetration(fit)
        with torch.no_grad():
            fit.ht += shift
    print(f"Final object scale multiplier {fit.logscale.exp().item():.3f}, hand translation scale {1 + fit.hand_scale.item():.3f}", flush=True)
    write_results(root,name,fit,mesh,work)


@torch.no_grad()
def choose_rotations(fit, R, t, scale):
    # Test local rotation and translation repairs, then score them against observations.
    steps = (R[1:] - R[:-1]).square().sum((1, 2))
    jumps = torch.where(steps > 8 * math.sin(math.radians(20)/2)**2)[0]
    median_t = torch.stack((t[:-2], t[1:-1], t[2:])).median(dim=0).values
    shifts = torch.where(torch.linalg.vector_norm(median_t-t[1:-1], dim=-1) > 0.015)[0]+1
    for frame in torch.unique(torch.cat((jumps, jumps+1, shifts))).tolist():
        if frame == 0 or frame == fit.count - 1:
            continue
        ids = torch.tensor([frame], device=fit.device)
        masks = fit.obs.masks[frame:frame+1].to(fit.device)
        depth = fit.obs.depth[frame:frame+1].to(fit.device)
        prev, current, following = R[frame-1], R[frame], R[frame+1]
        midpoint = prev @ axis_angle_to_matrix(matrix_to_axis_angle(prev.T @ following) * 0.5)
        translation = t[frame]
        proposals = [(r, translation) for r in (current, prev, following, midpoint)]
        proposals += [(r, median_t[frame-1]) for r in (current, midpoint)]
        scores = []
        for rotation, offset in proposals:
            rot, trans = rotation[None], offset[None]
            obj = (scale * fit.vertices) @ rot.transpose(-1,-2) + trans[:,None]
            alpha, z = fit.render(obj, fit.ofaces)
            lm, ld = observed_loss(alpha, z, masks[:,0], masks[:,1], depth)
            smooth = (rot - R[[frame-1,frame+1]]).square().sum()
            smooth += ((trans-t[[frame-1,frame+1]]) / fit.cfg.get("translation_smooth_unit", 1.0)).square().sum()
            scores.append(fit.cfg["mask_weight"]*lm.sum() + fit.cfg["depth_weight"]*ld.sum()
                          + fit.cfg["tapir_weight"]*fit.tracks.loss(ids,rot,trans,scale)
                          + fit.cfg["time_weight"]*smooth)
        best = int(torch.stack(scores).argmin())
        if best:
            rotation, translation = proposals[best]
            fit.orot[frame].copy_(matrix_to_axis_angle(rotation @ fit.R0[frame].T))
            fit.ot[frame].copy_(translation - fit.t0[frame])


def refine_tracks(fit, work, mesh):
    cfg, count = fit.cfg, fit.count
    if not cfg.get("tapir_weight", 0):
        return
    from track_loss import InsufficientTrackMatches, TrackLoss
    with torch.no_grad():
        ids = torch.arange(count, device=fit.device)
        R = axis_angle_to_matrix(fit.orot) @ fit.R0
        t = fit.t0 + fit.ot
        scale = fit.logscale.exp() * fit.s0
        poses = torch.cat((R, t.unsqueeze(-1)), dim=2)
        try:
            fit.tracks = TrackLoss(work, mesh, poses.cpu().numpy(), float(scale), fit.device)
        except InsufficientTrackMatches as exc:
            print(f"TAPIR held-out skipped, accepted=False ({exc})", flush=True)
            return
        before = fit.tracks.errors(ids, R, t, scale, True)[1]
        saved = (fit.orot.clone(), fit.ot.clone())
    choose_rotations(fit, R, t, scale)
    optimizer = torch.optim.Adam([fit.orot, fit.ot], lr=0.0005)
    fit.orot.requires_grad_(True)
    fit.ot.requires_grad_(True)
    for step in range(cfg["tapir_steps"]):
        optimizer.zero_grad()
        for batch in fit.chunks():
            fit.objective("object", batch).backward()
        if any(not p.grad.isfinite().all() for p in (fit.orot, fit.ot)):
            raise FloatingPointError("Invalid TAPIR gradient")
        optimizer.step()
    with torch.no_grad():
        R = axis_angle_to_matrix(fit.orot) @ fit.R0
        after = fit.tracks.errors(ids, R, fit.t0 + fit.ot, scale, True)[1]
        accepted = bool(before.numel() and after.isfinite().all() and after.median() < before.median())
        print(f"TAPIR held-out median px {before.median():.3f} -> {after.median():.3f}, accepted={accepted}")
        if not accepted:
            fit.orot.copy_(saved[0])
            fit.ot.copy_(saved[1])
    fit.orot.requires_grad_(False)
    fit.ot.requires_grad_(False)
    if not accepted:
        fit.tracks = None
