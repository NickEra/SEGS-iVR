"""
Emission mode renderer for Semantic Emission Model.

Reuses render.py's render_view (SH-mode rasterization path) with override_color=emission.
Computes emission-specific losses: L1+SSIM + normal consistency + emission smoothness.
"""

import torch
import torch.nn.functional as F
from gaussian_renderer.render import render_view
from utils.loss_utils import ssim, bilateral_smooth_loss
from utils.image_utils import psnr
from arguments import OptimizationParams


def render_emission(viewpoint_camera, pc, pipe, bg_color,
                    scaling_modifier=1.0, override_color=None,
                    opt: OptimizationParams = None,
                    is_training=False, dict_params=None, **kwargs):
    """
    Emission renderer: color = pc._emission, no Phong, no SH evaluation.
    Reuses render.py's render_view with override_color for rasterization.
    """
    emission_color = pc._emission.clamp(0, 1)

    # render.py render_view: features=normal, colors_precomp=emission_color
    results = render_view(
        viewpoint_camera, pc, pipe, bg_color,
        scaling_modifier=scaling_modifier,
        override_color=emission_color,
        computer_pseudo_normal=(opt is not None and opt.lambda_normal_render_depth > 0))

    results["hdr"] = viewpoint_camera.hdr

    if is_training and opt is not None:
        loss, tb_dict = _calculate_emission_loss(viewpoint_camera, pc, results, opt)
        results["loss"] = loss
        results["tb_dict"] = tb_dict

    return results


def _calculate_emission_loss(viewpoint_camera, pc, results, opt):
    """Emission-specific losses: reconstruction + normal + emission smoothness."""
    tb_dict = {"num_points": pc.get_xyz.shape[0]}

    rendered_image = results["render"]
    rendered_normal = results.get("normal")
    rendered_pseudo_normal = results.get("pseudo_normal")
    gt_image = viewpoint_camera.original_image.cuda()

    image_mask = getattr(viewpoint_camera, 'image_mask', None)
    if image_mask is not None:
        image_mask = image_mask.cuda()
    else:
        image_mask = torch.ones_like(gt_image[:1])

    # Core reconstruction loss: L1 + SSIM
    Ll1 = F.l1_loss(rendered_image, gt_image)
    ssim_val = ssim(rendered_image, gt_image)
    loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_val)

    tb_dict["loss_l1"] = Ll1.item()
    tb_dict["psnr"] = psnr(rendered_image, gt_image).mean().item()
    tb_dict["ssim"] = ssim_val.item()

    # Normal consistency: rendered normal vs pseudo-normal from depth
    if opt.lambda_normal_render_depth > 0 and rendered_pseudo_normal is not None \
       and rendered_normal is not None:
        loss_n = F.mse_loss(
            rendered_normal * image_mask,
            rendered_pseudo_normal.detach() * image_mask)
        loss = loss + opt.lambda_normal_render_depth * loss_n
        tb_dict["loss_normal_render_depth"] = loss_n.item()

    # Normal smoothness
    if opt.lambda_normal_smooth > 0 and rendered_normal is not None:
        loss_ns = bilateral_smooth_loss(rendered_normal, gt_image, image_mask)
        loss = loss + opt.lambda_normal_smooth * loss_ns
        tb_dict["loss_normal_smooth"] = loss_ns.item()

    # Emission spatial smoothness (reduces color noise from SH DC fitting artifacts)
    lambda_es = getattr(opt, 'lambda_emission_smooth', 0)
    if lambda_es > 0:
        loss_es = bilateral_smooth_loss(rendered_image, gt_image, image_mask)
        loss = loss + lambda_es * loss_es
        tb_dict["loss_emission_smooth"] = loss_es.item()

    # Opacity mask supervision (reuse existing)
    if opt.lambda_opacity > 0:
        o = results["opacity"].clamp(1e-6, 1 - 1e-6)
        Ll1_o = F.l1_loss(o, image_mask)
        ssim_o = ssim(o, image_mask)
        loss_o = (1.0 - opt.lambda_dssim) * Ll1_o + opt.lambda_dssim * (1.0 - ssim_o)
        loss = loss + opt.lambda_opacity * loss_o

    tb_dict["loss"] = loss.item()
    return loss, tb_dict
