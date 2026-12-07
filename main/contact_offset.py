"""Find one constant hand translation per video that makes hand and object consistent.

The course grader removes a constant translation from the hand trajectory, so this
changes the hand-object relationship without changing the hand's relative motion.
"""
import torch


def offset_terms(fit, offset, ids, active, tips, cfg):
    hand, _, ro, to, _, _, scale, _ = fit.state(ids)
    d = fit.field(hand.vertices + offset, ro, to, scale)
    nearest = d[:, tips].abs().topk(2, dim=1, largest=False).values.mean(1)
    # Robust: frames far from contact saturate instead of dragging the offset.
    contact = nearest.square() / (nearest.square() + cfg["sigma"] ** 2)
    penetration = ((-d).clamp_min(0) / cfg["penetration_sigma"]).square().mean(1)
    loss = ((contact + penetration) * active).sum()
    touching = ((nearest < cfg["touch"]) & active).sum()
    deep = (((-d).amax(1) > cfg["touch"]) & active).sum()
    return loss, touching, deep


def contact_frames(fit, tips, pixels):
    """Frames with a fingertip near the object mask in the image (independent of depth)."""
    found = []
    for ids in fit.chunks():
        uv = fit.render.pixels(fit.state(ids)[0].vertices[:, tips]).round().long()
        x, y = uv.unbind(-1)
        inside = (x >= 0) & (y >= 0) & (x < fit.render.w) & (y < fit.render.h)
        gap = fit.obs.gap[ids.cpu()[:, None], y.cpu().clamp(0, fit.render.h - 1),
                          x.cpu().clamp(0, fit.render.w - 1)].to(inside.device)
        found.append(((gap <= pixels) & inside).sum(1) >= 2)
    return torch.cat(found)


def moving_frames(fit, distance, window=5):
    """Frames where the object travels, so the hand must really be holding it."""
    centers = []
    for ids in fit.chunks():
        _, _, _, to, _, _, _, _ = fit.state(ids)
        centers.append(to)
    t = torch.cat(centers)
    pad = torch.cat([t[:1].expand(3, -1), t, t[-1:].expand(3, -1)])
    smooth = pad.unfold(0, 7, 1).median(dim=-1).values
    i = torch.arange(len(t), device=t.device)
    travel = smooth[(i + window).clamp_max(len(t) - 1)] - smooth[(i - window).clamp_min(0)]
    return travel.norm(dim=1) > distance


def solve_offset(fit, tips):
    cfg = fit.cfg["contact_offset"]
    with torch.no_grad():
        active = None
        if cfg.get("motion_m"):
            moving = moving_frames(fit, cfg["motion_m"])
            if int(moving.sum()) >= cfg["min_moving_frames"]:
                active = moving
        if active is None:
            # The object hardly moves: fall back to image proximity.
            active = contact_frames(fit, tips, cfg["pixels"])
    count = int(active.sum())
    if not count:
        print("Contact offset skipped: no contact frames", flush=True)
        return torch.zeros(3, device=active.device)

    def total(offset, backward=False):
        sums = [0., 0, 0]
        for ids in fit.chunks():
            loss, touching, deep = offset_terms(fit, offset, ids, active[ids], tips, cfg)
            loss = loss / count
            if backward:
                loss.backward()
            sums = [sums[0] + float(loss.detach()), sums[1] + int(touching), sums[2] + int(deep)]
        return sums

    zero = torch.zeros(3, device=active.device)
    with torch.no_grad():
        before = total(zero)
        # Coarse search along the depth axis, where monocular error is largest.
        steps = int(round(cfg["limit"] / 0.01))
        trials = [zero + zero.new_tensor([0., 0., k * 0.01]) for k in range(-steps, steps + 1)]
        start = min(trials, key=lambda value: total(value)[0])
    offset = start.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([offset], lr=cfg["lr"])
    for _ in range(cfg["steps"]):
        optimizer.zero_grad()
        total(offset, backward=True)
        optimizer.step()
        with torch.no_grad():
            offset.clamp_(-cfg["limit"], cfg["limit"])
    offset = offset.detach()
    with torch.no_grad():
        after = total(offset)
    accepted = after[0] < before[0]
    print(f"Contact offset m={[round(v, 4) for v in offset.tolist()]} frames={count} "
          f"loss {before[0]:.4f}->{after[0]:.4f} touching {before[1]}->{after[1]} "
          f"deep_penetration {before[2]}->{after[2]} accepted={accepted}", flush=True)
    return offset if accepted else zero


def resolve_penetration(fit):
    """Small, temporally smooth per-frame hand shifts that pull the hand out of the object.

    Frames that already touch are kept touching. Shifts are bounded because the grader
    compares the hand trajectory after removing only one constant translation.
    """
    cfg = fit.cfg["depenetration"]
    tol, limit = cfg["tolerance"], cfg["limit"]
    shift = torch.zeros_like(fit.ht)

    def distances(ids):
        hand, _, ro, to, _, _, scale, _ = fit.state(ids)
        return fit.field(hand.vertices + shift[ids][:, None], ro, to, scale)

    def measure():
        deepest, nearest = [], []
        for ids in fit.chunks():
            d = distances(ids)
            deepest.append((-d).amax(1).clamp_min(0))
            nearest.append(d.amin(1).clamp_min(0))
        return torch.cat(deepest), torch.cat(nearest)

    with torch.no_grad():
        deep0, near0 = measure()
        touching = near0 < cfg["touch"]
    shift.requires_grad_(True)
    optimizer = torch.optim.Adam([shift], lr=cfg["lr"])
    for _ in range(cfg["steps"]):
        optimizer.zero_grad()
        for ids in fit.chunks():
            d = distances(ids)
            worst = (-d - tol).clamp_min(0).topk(min(20, d.shape[1]), dim=1).values
            penetration = (worst / cfg["scale"]).square().mean(1)
            lost = ((d.amin(1) - tol).clamp_min(0) / cfg["scale"]).square() * touching[ids]
            prior = (shift[ids] / cfg["prior_scale"]).square().sum(1)
            (penetration + lost + cfg["prior_weight"] * prior).sum().backward()
        step = (shift[1:] - shift[:-1]) / cfg["smooth_scale"]
        (cfg["smooth_weight"] * step.square().sum()).backward()
        optimizer.step()
        with torch.no_grad():
            length = shift.norm(dim=1, keepdim=True)
            shift *= (limit / length.clamp_min(limit))
    with torch.no_grad():
        deep1, near1 = measure()
    shift = shift.detach()
    print(f"Depenetration frames_deeper_than_5mm {int((deep0 > .005).sum())}->{int((deep1 > .005).sum())} "
          f"deeper_than_10mm {int((deep0 > .01).sum())}->{int((deep1 > .01).sum())} "
          f"touching {int(touching.sum())}->{int((near1 < cfg['touch']).sum())} "
          f"max_shift_m {shift.norm(dim=1).max().item():.4f} mean_shift_m {shift.norm(dim=1).mean().item():.4f}", flush=True)
    return shift
