#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

#######################################################################################################################
##### NOTE: CODE IN THIS FILE IS NOT INCLUDED IN THE OVERALL PROJECT'S MIT LICENSE ####################################
##### USE OF THIS CODE FOLLOWS THE COPYRIGHT NOTICE ABOVE #####
#######################################################################################################################




import torch
import os
import math
import time 
import torch.nn.functional as F
import time 




from scene.oursfull import GaussianModel
from utils.sh_utils import eval_sh
from utils.graphics_utils import getProjectionMatrixCV, focal2fov, fov2focal




def train_ours_full(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None, GRsetting=None, GRzer=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    pointtimes = torch.ones((pc.get_xyz.shape[0],1), dtype=pc.get_xyz.dtype, requires_grad=False, device="cuda") + 0 # 
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False)

    rasterizer = GRzer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    pointopacity = pc.get_opacity

    trbfcenter = pc.get_trbfcenter
    trbfscale = pc.get_trbfscale
   

    trbfdistanceoffset = viewpoint_camera.timestamp * pointtimes - trbfcenter
    trbfdistance =  trbfdistanceoffset / torch.exp(trbfscale) 
    trbfoutput = basicfunction(trbfdistance)
    
    opacity = pointopacity * trbfoutput  # - 0.5
    pc.trbfoutput = trbfoutput

    cov3D_precomp = None

    scales = pc.get_scaling
    shs = None
    tforpoly = trbfdistanceoffset.detach()
    means3D = means3D +  pc._motion[:, 0:3] * tforpoly + pc._motion[:, 3:6] * tforpoly * tforpoly + pc._motion[:, 6:9] * tforpoly *tforpoly * tforpoly
    rotations = pc.get_rotation(tforpoly) # to try use 
    colors_precomp = pc.get_features(tforpoly)
    rendered_image, radii, depth = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    rendered_image = pc.rgbdecoder(rendered_image.unsqueeze(0), viewpoint_camera.rays, viewpoint_camera.timestamp) # 1 , 3
    rendered_image = rendered_image.squeeze(0)
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "opacity": opacity,
            "depth": depth}




def test_ours_full(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None, GRsetting=None, GRzer=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    torch.cuda.synchronize()
    startime = time.time()

    pointtimes = torch.ones((pc.get_xyz.shape[0],1), dtype=pc.get_xyz.dtype, requires_grad=False, device="cuda") + 0 # 
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False)

    rasterizer = GRzer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    pointopacity = pc.get_opacity

    trbfcenter = pc.get_trbfcenter
    trbfscale = pc.get_trbfscale
   

    trbfdistanceoffset = viewpoint_camera.timestamp * pointtimes - trbfcenter
    trbfdistance =  trbfdistanceoffset / torch.exp(trbfscale) 
    trbfoutput = basicfunction(trbfdistance)
    
    opacity = pointopacity * trbfoutput  # - 0.5
    pc.trbfoutput = trbfoutput

    cov3D_precomp = None

    scales = pc.get_scaling
    shs = None
    tforpoly = trbfdistanceoffset.detach()
    means3D = means3D +  pc._motion[:, 0:3] * tforpoly + pc._motion[:, 3:6] * tforpoly * tforpoly + pc._motion[:, 6:9] * tforpoly *tforpoly * tforpoly
    rotations = pc.get_rotation(tforpoly) # to try use 
    colors_precomp = pc.get_features(tforpoly)
    rendered_image, radii, depth = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    rendered_image = pc.rgbdecoder(rendered_image.unsqueeze(0), viewpoint_camera.rays, viewpoint_camera.timestamp) # 1 , 3
    rendered_image = rendered_image.squeeze(0)
    torch.cuda.synchronize()
    duration = time.time() - startime 

    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "opacity": opacity,
            "depth": depth,
            "duration":duration}


def test_ours_full_fused(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None, GRsetting=None, GRzer=None):

 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
     
    try: 
        getattr(pc.rgbdecoder, "sigmoid")
        usesigmoid = True 
    except:
        usesigmoid = False 

    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0


    torch.cuda.synchronize()
    startime = time.time()#perf_counter

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False)

    rasterizer = GRzer(raster_settings=raster_settings)
    
    


    tforpoly = viewpoint_camera.timestamp - pc.get_trbfcenter
    rotations = pc.get_rotation(tforpoly) # to try use 
    colors_precomp = pc.get_features(tforpoly)

    
    means2D = screenspace_points
   

    cov3D_precomp = None

    #scales = pc.get_scaling

    shs = None
    # sandwichold 2,3
    rendered_image, radii = rasterizer(
        timestamp = viewpoint_camera.timestamp, 
        trbfcenter = pc.get_trbfcenter,
        trbfscale = pc.computedtrbfscale ,
        motion = pc._motion,
        means3D = pc.get_xyz,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = pc.computedopacity,
        scales = pc.computedscales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp,
        mlp1 = pc.rgbdecoder.mlp1.weight.squeeze(3).squeeze(2).flatten(), 
        mlp2 = pc.rgbdecoder.mlp2.weight.squeeze(3).squeeze(2).flatten(),
        rayimage = viewpoint_camera.rayd)
    # add sigmoid for n3d dataset, but should be even faster in the cuda
    if usesigmoid == True:
        rendered_image = torch.sigmoid(rendered_image)
    else:
        pass 
    torch.cuda.synchronize()
    duration = time.time() - startime #

    # INTER_CUBIC
    rendered_image = rendered_image.squeeze(0)


    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "rawrendered_image": rendered_image,
             "duration": duration}



def test_ours_lite(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None,GRsetting=None, GRzer=None):

    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0

    torch.cuda.synchronize()
    startime = time.time()

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False,
        T_threshold=getattr(viewpoint_camera, 'T_threshold', 0.0001))

    rasterizer = GRzer(raster_settings=raster_settings)
    
    


    tforpoly = viewpoint_camera.timestamp - pc.get_trbfcenter
    rotations = pc.get_rotation(tforpoly) # to try use 
    colors_precomp = pc.get_features(tforpoly, campos=viewpoint_camera.camera_center)

    
    means2D = screenspace_points
   

    cov3D_precomp = None


    shs = None
 
    rendered_image, radii = rasterizer(
        timestamp = viewpoint_camera.timestamp, 
        trbfcenter = pc.get_trbfcenter,
        trbfscale = pc.computedtrbfscale ,
        motion = pc._motion,
        means3D = pc.get_xyz,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = pc.computedopacity,
        scales = pc.computedscales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)
    
    
    torch.cuda.synchronize()
    duration = time.time() - startime 
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "duration":duration}




def _box_active_index(pc, timestamp):
    """Indices of the Gaussians present at `timestamp` under dynamic_window=box.

    `pc` is the dynamic GaussianModel or a CombinedGaussians (dynamic || static);
    static Gaussians are always present.
    """
    dyn = getattr(pc, '_dyn', pc)
    seg = getattr(dyn, 'box_train_seg', None)
    if seg is None:
        seg = min(round(timestamp * dyn.box_duration) // dyn.box_p, dyn.box_nseg - 1)
    idx = torch.nonzero(dyn.box_seg_ids() == seg).squeeze(1)
    if dyn is not pc:
        n_dyn = dyn.get_xyz.shape[0]
        idx = torch.cat([idx, torch.arange(n_dyn, pc.get_xyz.shape[0], device=idx.device)])
    return idx


_DBG_N = [0]
def _dbg_tiles(cam, xyz, sc, q, op):
    if _DBG_N[0] >= 30: return
    _DBG_N[0] += 1
    with torch.no_grad():
        xyz = xyz.detach().float(); sc = sc.detach().float() * 1.0; q = torch.nn.functional.normalize(q.detach().float(), dim=1)
        w, x, y, z = q.T
        R = torch.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], 1).view(-1, 3, 3)
        M = R * sc[:, None, :]; C3 = M @ M.transpose(1, 2)
        V = cam.world_view_transform.float()   # row-vector convention: p_view = [p,1] @ V
        pc_ = xyz @ V[:3, :3] + V[3, :3]; zc = pc_[:, 2]; ok = zc > 0.2
        Wd, H = int(cam.image_width), int(cam.image_height)
        fx = Wd / (2 * math.tan(cam.FoVx * 0.5)); fy = H / (2 * math.tan(cam.FoVy * 0.5))
        zz = zc.clamp(min=0.2); J = torch.zeros(len(xyz), 2, 3, device=xyz.device)
        J[:, 0, 0] = fx/zz; J[:, 0, 2] = -fx*pc_[:, 0]/zz**2; J[:, 1, 1] = fy/zz; J[:, 1, 2] = -fy*pc_[:, 1]/zz**2
        T = J @ V[:3, :3].T; C2 = T @ C3 @ T.transpose(1, 2); a, b, d = C2[:, 0, 0]+0.3, C2[:, 0, 1], C2[:, 1, 1]+0.3
        mid = (a+d)/2; lam = mid + torch.sqrt((mid*mid - (a*d-b*b)).clamp(min=0.1)); r = torch.ceil(3*torch.sqrt(lam))
        u = fx*pc_[:, 0]/zz + Wd/2; v = fy*pc_[:, 1]/zz + H/2; gx, gy = (Wd+15)//16, (H+15)//16
        x0 = ((u-r)/16).floor().clamp(0, gx); x1 = ((u+r+15)/16).floor().clamp(0, gx); y0 = ((v-r)/16).floor().clamp(0, gy); y1 = ((v+r+15)/16).floor().clamp(0, gy)
        t = ((x1-x0)*(y1-y0)).double() * ok
        vis = (op.detach().squeeze(1) >= 1/255)
        nf = lambda a: int((~torch.isfinite(a.detach().float())).reshape(len(a), -1).any(1).sum())
        bad = ~torch.isfinite(r) | (r > 1e5)
        print(f"[dbg_tiles2] non-finite: scale {nf(sc)} rot {nf(q)} opacity {nf(op)} | r max {r[torch.isfinite(r)].max().item():.3g} r>1e5 or non-finite {int(bad.sum())} (passing cull {int((bad & vis).sum())}) | z<0.2 {int((~ok).sum())} | lam max {lam[torch.isfinite(lam)].max().item():.3g} | scale max {sc.max().item():.3g}", flush=True)
        print(f"[dbg_tiles] cam {getattr(cam,'image_name','?')} t={float(cam.timestamp):.3f} P={len(xyz):,} tiles={t.sum().item():,.0f} ({t.sum().item()/2**31:.2f}x2^31) | passing cull {int(vis.sum()):,} tiles {t[vis].sum().item():,.0f} | (>4000 tile) {(t>4000).sum().item():,} | |xyz| max {xyz.norm(dim=1).max().item():.1f} | nan {int(torch.isnan(xyz).any(1).sum())}", flush=True)

def train_ours_lite(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None, GRsetting=None, GRzer=None):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    pointtimes = torch.ones((pc.get_xyz.shape[0],1), dtype=pc.get_xyz.dtype, requires_grad=False, device="cuda") + 0 #
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        **({'T_threshold': getattr(viewpoint_camera, 'T_threshold', 0.0001)}
           if 'T_threshold' in GRsetting._fields else {}))

    rasterizer = GRzer(raster_settings=raster_settings)

    if getattr(pc, 'box_window', False):
        # box window: only the Gaussians of the segment covering this frame are rasterized
        # (constant opacity inside the window, absent outside), so only they receive gradient.
        idx = _box_active_index(pc, viewpoint_camera.timestamp)
        tforpoly = (viewpoint_camera.timestamp * pointtimes - pc.get_trbfcenter).detach()
        motion = pc._motion
        means3D = (pc.get_xyz + motion[:, 0:3] * tforpoly + motion[:, 3:6] * tforpoly * tforpoly
                   + motion[:, 6:9] * tforpoly * tforpoly * tforpoly)[idx]
        opacity = pc.get_opacity[idx]
        pc.trbfoutput = torch.ones_like(pointtimes)
        rendered_image, radii_active, depth = rasterizer(
            means3D = means3D,
            means2D = screenspace_points[idx],
            shs = None,
            colors_precomp = pc.get_features(tforpoly, campos=viewpoint_camera.camera_center)[idx],
            opacities = opacity,
            scales = pc.get_scaling[idx],
            rotations = pc.get_rotation(tforpoly)[idx],
            cov3D_precomp = None)
        radii = torch.zeros(pointtimes.shape[0], dtype=radii_active.dtype, device=radii_active.device)
        radii[idx] = radii_active
        return {"render": rendered_image,
                "viewspace_points": screenspace_points,
                "visibility_filter" : radii > 0,
                "radii": radii,
                "opacity": opacity,
                "depth": depth}

    means3D = pc.get_xyz
    means2D = screenspace_points
    pointopacity = pc.get_opacity

    trbfcenter = pc.get_trbfcenter
    trbfscale = pc.get_trbfscale

    trbfdistanceoffset = viewpoint_camera.timestamp * pointtimes - trbfcenter

    if getattr(pc, 'static_opacity', False):
        # ours1: opacity is static — skip trbf modulation.
        # Use trbfdistanceoffset without detach so trbf_center gets gradient via position.
        tforpoly = trbfdistanceoffset
        opacity = pointopacity
        pc.trbfoutput = torch.ones_like(pointopacity)
    else:
        tforpoly = trbfdistanceoffset.detach()
        trbfdistance = trbfdistanceoffset / torch.exp(trbfscale)
        trbfoutput = basicfunction(trbfdistance)
        opacity = pointopacity * trbfoutput  # - 0.5
        pc.trbfoutput = trbfoutput

        if getattr(pc, 'rbf_cull', False):
            # Gaussians whose opacity x temporal weight is below 1/255 are skipped by the
            # rasterizer at every pixel (zero colour, zero gradient) → leave them out.
            idx = torch.nonzero(opacity.detach().squeeze(1) >= getattr(pc, 'rbf_cull_eps', 1.0 / 255.0)).squeeze(1)
            if (getattr(pc, 'rbf_cull_fast', False) and not hasattr(pc, '_dyn')
                    and pc._features_rest.numel() == 0):
                # select first, then evaluate motion / rotation / colour only for the selected ones
                tp = tforpoly[idx]
                motion = pc._motion[idx]
                means3D = (pc.get_xyz[idx] + motion[:, 0:3] * tp + motion[:, 3:6] * tp * tp
                           + motion[:, 6:9] * tp * tp * tp)
                pc.delta_t = tforpoly            # full-size, as get_rotation() would leave it
                rotations = pc.rotation_activation(pc._rotation[idx] + tp * pc._omega[idx])
                colors_precomp = pc._features_dc[idx]
                scales = pc.scaling_activation(pc._scaling[idx])
            else:
                motion = pc._motion
                means3D = (means3D + motion[:, 0:3] * tforpoly + motion[:, 3:6] * tforpoly * tforpoly
                           + motion[:, 6:9] * tforpoly * tforpoly * tforpoly)[idx]
                colors_precomp = pc.get_features(tforpoly, campos=viewpoint_camera.camera_center)[idx]
                scales = pc.get_scaling[idx]
                rotations = pc.get_rotation(tforpoly)[idx]
            rendered_image, radii_active, depth = rasterizer(
                means3D = means3D,
                means2D = screenspace_points[idx],
                shs = None,
                colors_precomp = colors_precomp,
                opacities = opacity[idx],
                scales = scales,
                rotations = rotations,
                cov3D_precomp = None)
            radii = torch.zeros(pointtimes.shape[0], dtype=radii_active.dtype, device=radii_active.device)
            radii[idx] = radii_active
            return {"render": rendered_image,
                    "viewspace_points": screenspace_points,
                    "visibility_filter" : radii > 0,
                    "radii": radii,
                    "opacity": opacity,
                    "depth": depth}

    cov3D_precomp = None

    scales = pc.get_scaling

    shs = None
    means3D = means3D +  pc._motion[:, 0:3] * tforpoly + pc._motion[:, 3:6] * tforpoly * tforpoly + pc._motion[:, 6:9] * tforpoly *tforpoly * tforpoly

    rotations = pc.get_rotation(tforpoly) # to try use
    colors_precomp = pc.get_features(tforpoly, campos=viewpoint_camera.camera_center)
    if os.environ.get("DBG_TILES"):   
        _dbg_tiles(viewpoint_camera, means3D, scales, rotations, opacity)

    rendered_image, radii, depth = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "opacity": opacity,
            "depth": depth}


def train_ours_fullss(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None, GRsetting=None, GRzer=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    pointtimes = torch.ones((pc.get_xyz.shape[0],1), dtype=pc.get_xyz.dtype, requires_grad=False, device="cuda") + 0 # 
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False)

    rasterizer = GRzer(raster_settings=raster_settings)

    
    means3D = pc.get_xyz
    means2D = screenspace_points
    pointopacity = pc.get_opacity

    trbfcenter = pc.get_trbfcenter
    trbfscale = pc.get_trbfscale
   

    trbfdistanceoffset = viewpoint_camera.timestamp * pointtimes - trbfcenter
    trbfdistance =  trbfdistanceoffset / torch.exp(trbfscale) 
    trbfoutput = basicfunction(trbfdistance)
    opacity = pointopacity * trbfoutput  # - 0.5

    pc.trbfoutput = trbfoutput
    cov3D_precomp = None

    scales = pc.get_scaling

    shs = None
    
    tforpoly = trbfdistanceoffset.detach()

    means3D = means3D +  pc._motion[:, 0:3] * tforpoly + pc._motion[:, 3:6] * tforpoly * tforpoly + pc._motion[:, 6:9] * tforpoly *tforpoly * tforpoly

    rotations = pc.get_rotation(tforpoly)


    colors_precomp = pc.get_features(tforpoly)
    rendered_image, radii, depth = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    rawrendered_image = pc.rgbdecoder(rendered_image.unsqueeze(0), viewpoint_camera.rayd) # 1 , 3
    newiamge = F.grid_sample(rawrendered_image, viewpoint_camera.fisheyemapper, mode='bicubic', padding_mode='zeros', align_corners=True)
    # INTER_CUBIC
    rendered_image = F.interpolate(newiamge, size=(int(0.5*viewpoint_camera.image_height) , int(0.5*viewpoint_camera.image_width)), mode='bicubic', align_corners=True)
    #rendered_image = torch.clamp(rendered_image, min=0.0, max=1.0)# 
  
    rendered_image = rendered_image.squeeze(0)
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "opacity": opacity,
            "rawrendered_image": rawrendered_image,
            "depth": depth}




def test_ours_fullss_fused(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None, GRsetting=None, GRzer=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!

    pc.rgbdecoder.mlp2.weight.shape (3,6,1,1)

    pc.rgbdecoder.mlp2.weight.flatten()[0:6] = pc.rgbdecoder.mlp2.weight[0]

    # https://stackoverflow.com/questions/76949152/why-does-pytorchs-linear-layer-store-the-weight-in-shape-out-in-and-transpos
    # store in (outfeature, infeature) order..
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    # mapperss = viewpoint_camera.fisheyemapper.permute(0,3,1,2) 
    # mapperoriginsize =  F.interpolate(mapperss, size=(int(0.5*viewpoint_camera.image_height) , int(0.5*viewpoint_camera.image_width)), mode='bicubic', align_corners=True)
    # mapperoriginsize = mapperoriginsize.permute(0,2,3,1)


    torch.cuda.synchronize()
    startime = time.time()#perf_counter

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False)

    rasterizer = GRzer(raster_settings=raster_settings)
    
    


    tforpoly = viewpoint_camera.timestamp - pc.get_trbfcenter
    rotations = pc.get_rotation(tforpoly) # to try use 
    colors_precomp = pc.get_features(tforpoly)

    
    means2D = screenspace_points
   

    cov3D_precomp = None

    #scales = pc.get_scaling

    shs = None
    # sandwichold 2,3
    rendered_image, radii = rasterizer(
        timestamp = viewpoint_camera.timestamp, 
        trbfcenter = pc.get_trbfcenter,
        trbfscale = pc.computedtrbfscale ,
        motion = pc._motion,
        means3D = pc.get_xyz,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = pc.computedopacity,
        scales = pc.computedscales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp,
        mlp1 = pc.rgbdecoder.mlp1.weight.squeeze(3).squeeze(2).flatten(),
        mlp2 = pc.rgbdecoder.mlp2.weight.squeeze(3).squeeze(2).flatten(),
        rayimage = viewpoint_camera.rayd)

    torch.cuda.synchronize()
    duration = time.time() - startime #

    rendered_image = F.grid_sample(rendered_image.unsqueeze(0), viewpoint_camera.fisheyemapper, mode='bicubic', padding_mode='zeros', align_corners=True)
    # INTER_CUBIC
    rendered_image = F.interpolate(rendered_image, size=(int(0.5*viewpoint_camera.image_height) , int(0.5*viewpoint_camera.image_width)), mode='bicubic', align_corners=True)
    rendered_image = rendered_image.squeeze(0)


    # rendered_image = F.grid_sample(rendered_image.unsqueeze(0), mapperoriginsize, mode='bicubic', padding_mode='zeros', align_corners=True)
    #  rawrendered_image = pc.rgbdecoder(rendered_image.unsqueeze(0), viewpoint_camera.rays) # 1 , 3      
    ## rendered_image = rendered_image #[0:3,:,:]
    # rendered_image = torch.sigmoid(rendered_image) # sigmoid not fused.
    #rendered_image = rendered_image.squeeze(0)
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "rawrendered_image": rendered_image,
             "duration": duration}



def test_ours_fullss(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None, GRsetting=None, GRzer=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    pointtimes = torch.ones((pc.get_xyz.shape[0],1), dtype=pc.get_xyz.dtype, requires_grad=False, device="cuda") + 0 # 
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    torch.cuda.synchronize()
    startime = time.time()#perf_counter

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False)

    rasterizer = GRzer(raster_settings=raster_settings)

    
    means3D = pc.get_xyz
    means2D = screenspace_points
    pointopacity = pc.get_opacity

    trbfcenter = pc.get_trbfcenter
    trbfscale = pc.get_trbfscale
   

    trbfdistanceoffset = viewpoint_camera.timestamp * pointtimes - trbfcenter
    trbfdistance =  trbfdistanceoffset / torch.exp(trbfscale) 
    trbfoutput = basicfunction(trbfdistance)
    opacity = pointopacity * trbfoutput  # - 0.5

    pc.trbfoutput = trbfoutput
    cov3D_precomp = None

    scales = pc.get_scaling

    shs = None
    
    tforpoly = trbfdistanceoffset.detach()

    means3D = means3D +  pc._motion[:, 0:3] * tforpoly + pc._motion[:, 3:6] * tforpoly * tforpoly + pc._motion[:, 6:9] * tforpoly *tforpoly * tforpoly

    rotations = pc.get_rotation(tforpoly)


    colors_precomp = pc.get_features(tforpoly)
    rendered_image, radii, depth = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    rawrendered_image = pc.rgbdecoder(rendered_image.unsqueeze(0), viewpoint_camera.rayd) # 1 , 3
    newiamge = F.grid_sample(rawrendered_image, viewpoint_camera.fisheyemapper, mode='bicubic', padding_mode='zeros', align_corners=True)
    # INTER_CUBIC
    rendered_image = F.interpolate(newiamge, size=(int(0.5*viewpoint_camera.image_height) , int(0.5*viewpoint_camera.image_width)), mode='bicubic', align_corners=True)

    torch.cuda.synchronize()
    duration = time.time() - startime
    
    rendered_image = rendered_image.squeeze(0)
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "opacity": opacity,
            "rawrendered_image": rawrendered_image,
            "depth": depth,
            "duration":duration}







def train_ours_litess(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None, GRsetting=None, GRzer=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    pointtimes = torch.ones((pc.get_xyz.shape[0],1), dtype=pc.get_xyz.dtype, requires_grad=False, device="cuda") + 0 # 
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False)

    rasterizer = GRzer(raster_settings=raster_settings)

    
    means3D = pc.get_xyz
    means2D = screenspace_points
    pointopacity = pc.get_opacity

    trbfcenter = pc.get_trbfcenter
    trbfscale = pc.get_trbfscale
   

    trbfdistanceoffset = viewpoint_camera.timestamp * pointtimes - trbfcenter
    trbfdistance =  trbfdistanceoffset / torch.exp(trbfscale) 
    trbfoutput = basicfunction(trbfdistance)
    
    opacity = pointopacity * trbfoutput  # - 0.5
    pc.trbfoutput = trbfoutput

    cov3D_precomp = None

    scales = pc.get_scaling

    shs = None
    tforpoly = trbfdistanceoffset.detach()
    means3D = means3D +  pc._motion[:, 0:3] * tforpoly + pc._motion[:, 3:6] * tforpoly * tforpoly + pc._motion[:, 6:9] * tforpoly *tforpoly * tforpoly

    rotations = pc.get_rotation(tforpoly) # to try use 
    colors_precomp = pc.get_features(tforpoly)

    rendered_image, radii, depth = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)

    rawrendered_image = rendered_image.unsqueeze(0)  
    newiamge = F.grid_sample(rawrendered_image, viewpoint_camera.fisheyemapper, mode='bicubic', padding_mode='zeros', align_corners=True)
    # INTER_CUBIC
    rendered_image = F.interpolate(newiamge, size=(int(0.5*viewpoint_camera.image_height) , int(0.5*viewpoint_camera.image_width)), mode='bicubic', align_corners=True)
    #rendered_image = torch.clamp(rendered_image, min=0.0, max=1.0)# 
  
    rendered_image = rendered_image.squeeze(0)
    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "opacity": opacity,
            "rawrendered_image": rawrendered_image,
            "depth": depth}




def test_ours_litess(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, basicfunction = None,GRsetting=None, GRzer=None):
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0


    torch.cuda.synchronize()


    startime = time.time()

    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GRsetting(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False)

    rasterizer = GRzer(raster_settings=raster_settings)    


    tforpoly = viewpoint_camera.timestamp - pc.get_trbfcenter
    rotations = pc.get_rotation(tforpoly) # to try use 
    colors_precomp = pc.get_features(tforpoly)

    
    means2D = screenspace_points
   

    cov3D_precomp = None


    shs = None
 
    rendered_image, radii = rasterizer(
        timestamp = viewpoint_camera.timestamp, 
        trbfcenter = pc.get_trbfcenter,
        trbfscale = pc.computedtrbfscale ,
        motion = pc._motion,
        means3D = pc.get_xyz,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = pc.computedopacity,
        scales = pc.computedscales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)
    
    torch.cuda.synchronize()
    duration = time.time() - startime #

    rendered_image = F.grid_sample(rendered_image.unsqueeze(0), viewpoint_camera.fisheyemapper, mode='bicubic', padding_mode='zeros', align_corners=True)
    # INTER_CUBIC
    rendered_image = F.interpolate(rendered_image, size=(int(0.5*viewpoint_camera.image_height) , int(0.5*viewpoint_camera.image_width)), mode='bicubic', align_corners=True)
    rendered_image = rendered_image.squeeze(0)


    return {"render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : radii > 0,
            "radii": radii,
            "duration":duration}
