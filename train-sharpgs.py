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

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render_sharp, network_gui
import sys
from scene import Scene, SharpGaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import torchvision.transforms as transforms
from PIL import Image
from diff_blur_2pass import ImageBlur
import torchvision.utils as vutils

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = SharpGaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, opt)
    gaussians.training_setup(opt)
    img_blurer = ImageBlur()
    
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    
    if opt.viz_select:
        save_path = f"{dataset.model_path}/viz/select.log"
        os.makedirs(f"{dataset.model_path}/viz", exist_ok=True)
        with open(save_path, "w") as file:
            file.write(f"Iteration, GS, SIG\n")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)
    
    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
        
    for iteration in range(first_iter, opt.iterations + 1):
        if opt.viz_select and iteration == opt.densify_until_iter:
            break
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render_sharp(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background
        
        sigma_pass = True if iteration < opt.densify_until_iter else False
            
        render_pkg = render_sharp(viewpoint_cam, gaussians, pipe, bg, sigma_pass=sigma_pass)
        image, sigma_map, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["sigma"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        
        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        gs_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))
        
        loss = gs_loss
        
        if iteration < opt.densify_until_iter:
            inv_sharp_mask = viewpoint_cam.inv_sharp_mask.cuda()
            blurred_gt = img_blurer(gt_image.contiguous(), sigma_map.contiguous())
            gt_for_blur = image.clone().detach()
            
            Ll1_blur = l1_loss(blurred_gt, gt_for_blur)
            blur_loss = (1.0 - opt.lambda_dssim) * Ll1_blur + opt.lambda_dssim * (1.0 - ssim(blurred_gt, gt_for_blur))
            # blur_loss = Ll1_blur
            
            if opt.use_reg:
                blur_loss = (1.0-opt.reg) * blur_loss + opt.reg * torch.mean(inv_sharp_mask * sigma_map/gaussians.MAX_SIGMA)
            
            loss = loss + blur_loss
            
        # if not opt.dp_only and opt.sigma_reg:
        #     sigma = gaussians.get_pure_sigma.clone().detach()
        #     # loss = loss + args.opacity_reg * torch.abs(gaussians.get_opacity * sigma).mean()
        #     loss = loss + args.scale_reg * torch.abs(gaussians.get_scaling * sigma).mean()
        
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * gs_loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(tb_writer, iteration, Ll1, gs_loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render_sharp, (pipe, background))
            if (iteration in saving_iterations and opt.viz_select==False):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    # if opt.viz_select and iteration % 1000 == 0:
                    #     test_viewpoint_stack = scene.getTestCameras().copy()
                    #     grads_norms = gaussians.xyz_gradient_accum / gaussians.denom
                    #     grads_norms[grads_norms.isnan()] = 0.0
                    #     buf = io.BytesIO()
                    #     torch.save(gaussians.capture(), buf)
                    #     buf.seek(0)

                    #     tmp_gs = SharpGaussianModel(gaussians.max_sh_degree, max_sigma=gaussians.MAX_SIGMA)
                    #     state = torch.load(buf, map_location='cuda')
                    #     tmp_gs.restore(state, opt)
                        
                    #     for test_i, test_view in enumerate(test_viewpoint_stack):
                    #         test_gt = test_view.original_image.cuda()
                    #         render_test_pkg = render_sharp(test_view, tmp_gs, pipe, bg, sigma_pass=True, viz_pass=True, grad_norms=grads_norms)
                    #         test_gs, test_sigma_map, grad_map, grad_map2 = render_test_pkg["render"], render_test_pkg["sigma"], render_test_pkg["norm"], render_test_pkg["grad_map"]
                            
                    #         Ll1 = l1_loss(test_gs, test_gt)
                    #         test_gs_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(test_gs, test_gt))
                    #         test_gs_loss.backward()
                            
                    #         grad_map2 = grad_map2.grad
                            
                    #         gs_path = f"{scene.model_path}/viz/gs/{iteration}"
                    #         os.makedirs(gs_path, exist_ok=True)
                    #         vutils.save_image(test_gs, f'{gs_path}/{test_i}.png')
                            
                    #         gt_path = f"{scene.model_path}/viz/gt/{iteration}"
                    #         os.makedirs(gt_path, exist_ok=True)
                    #         vutils.save_image(test_gt, f'{gt_path}/{test_i}.png')
                            
                    #         blurred_test_gt = img_blurer(test_gt.contiguous(), test_sigma_map.contiguous())
                    #         blur_gt_path = f"{scene.model_path}/viz/blurredGT/{iteration}"
                    #         os.makedirs(blur_gt_path, exist_ok=True)
                    #         vutils.save_image(blurred_test_gt, f'{blur_gt_path}/{test_i}.png')
                            
                    #         map_path = f"{scene.model_path}/viz/sigma/{iteration}"
                    #         os.makedirs(map_path, exist_ok=True)
                    #         norm_sig = test_sigma_map/gaussians.MAX_SIGMA
                    #         vutils.save_image(norm_sig, f'{map_path}/{test_i}.png')
                            
                    #         map_path = f"{scene.model_path}/viz/sigma(minmax)/{iteration}"
                    #         os.makedirs(map_path, exist_ok=True)
                    #         norm_sig = (norm_sig-norm_sig.min())/(norm_sig.max()-norm_sig.min())
                    #         norm_sig[norm_sig.isnan()] = 0.0
                    #         vutils.save_image(norm_sig, f'{map_path}/{test_i}.png')
                            
                    #         cur_grad_map = grad_map[0]
                    #         grad_path = f"{scene.model_path}/viz/grad/{iteration}"
                    #         os.makedirs(grad_path, exist_ok=True)
                    #         vutils.save_image(cur_grad_map, f'{grad_path}/{test_i}.png')
                        
                    #         grad_path = f"{scene.model_path}/viz/grad(minmax)/{iteration}"
                    #         os.makedirs(grad_path, exist_ok=True)
                    #         cur_grad_map = (cur_grad_map-cur_grad_map.min())/(cur_grad_map.max()-cur_grad_map.min())
                    #         cur_grad_map[cur_grad_map.isnan()] = 0.0
                    #         vutils.save_image(cur_grad_map, f'{grad_path}/{test_i}.png')
                            
                    #         cur_grad_map = grad_map[1]
                    #         grad_path = f"{scene.model_path}/viz/grad-alpha/{iteration}"
                    #         os.makedirs(grad_path, exist_ok=True)
                    #         vutils.save_image(cur_grad_map, f'{grad_path}/{test_i}.png')
                        
                    #         grad_path = f"{scene.model_path}/viz/grad-alpha(minmax)/{iteration}"
                    #         os.makedirs(grad_path, exist_ok=True)
                    #         cur_grad_map = (cur_grad_map-cur_grad_map.min())/(cur_grad_map.max()-cur_grad_map.min())
                    #         cur_grad_map[cur_grad_map.isnan()] = 0.0
                    #         vutils.save_image(cur_grad_map, f'{grad_path}/{test_i}.png')
                            
                    #         cur_grad_map = grad_map[2]
                    #         grad_path = f"{scene.model_path}/viz/grad-blend/{iteration}"
                    #         os.makedirs(grad_path, exist_ok=True)
                    #         vutils.save_image(cur_grad_map, f'{grad_path}/{test_i}.png')
                        
                    #         grad_path = f"{scene.model_path}/viz/grad-blend(minmax)/{iteration}"
                    #         os.makedirs(grad_path, exist_ok=True)
                    #         cur_grad_map = (cur_grad_map-cur_grad_map.min())/(cur_grad_map.max()-cur_grad_map.min())
                    #         cur_grad_map[cur_grad_map.isnan()] = 0.0
                    #         vutils.save_image(cur_grad_map, f'{grad_path}/{test_i}.png')
                            
                    #         grad2_path = f"{scene.model_path}/viz/grad2/{iteration}"
                    #         os.makedirs(grad2_path, exist_ok=True)
                    #         vutils.save_image(grad_map2, f'{grad2_path}/{test_i}.png')
                            
                    #         grad2_path = f"{scene.model_path}/viz/grad2(minmax)/{iteration}"
                    #         os.makedirs(grad2_path, exist_ok=True)
                    #         grad_map2 = (grad_map2-grad_map2.min())/(grad_map2.max()-grad_map2.min())
                    #         grad_map2[grad_map2.isnan()] = 0.0
                    #         vutils.save_image(grad_map2, f'{grad2_path}/{test_i}.png')
                            
                    #         with torch.no_grad():
                    #             tmp_gs.optimizer.zero_grad(set_to_none = True)
                    if opt.viz_select and iteration % 1000 == 0:
                        test_viewpoint_stack = scene.getTestCameras().copy()
                        for test_i, test_view in enumerate(test_viewpoint_stack):
                            test_gt = test_view.original_image.cuda()
                            render_test_pkg = render_sharp(test_view, gaussians, pipe, bg, sigma_pass=True)
                            test_gs, test_sigma_map = render_test_pkg["render"], render_test_pkg["sigma"]
                            
                            gs_path = f"{scene.model_path}/viz/gs/{iteration}"
                            os.makedirs(gs_path, exist_ok=True)
                            vutils.save_image(test_gs, f'{gs_path}/{test_i}.png')
                            
                            gt_path = f"{scene.model_path}/viz/gt/{iteration}"
                            os.makedirs(gt_path, exist_ok=True)
                            vutils.save_image(test_gt, f'{gt_path}/{test_i}.png')
                            
                            blurred_test_gt = img_blurer(test_gt.contiguous(), test_sigma_map.contiguous())
                            blur_gt_path = f"{scene.model_path}/viz/blurredGT/{iteration}"
                            os.makedirs(blur_gt_path, exist_ok=True)
                            vutils.save_image(blurred_test_gt, f'{blur_gt_path}/{test_i}.png')
                            
                            map_path = f"{scene.model_path}/viz/sigma/{iteration}"
                            os.makedirs(map_path, exist_ok=True)
                            norm_sig = test_sigma_map/gaussians.MAX_SIGMA
                            vutils.save_image(norm_sig, f'{map_path}/{test_i}.png')
                            
                            map_path = f"{scene.model_path}/viz/sigma(minmax)/{iteration}"
                            os.makedirs(map_path, exist_ok=True)
                            norm_sig = (norm_sig-norm_sig.min())/(norm_sig.max()-norm_sig.min())
                            norm_sig[norm_sig.isnan()] = 0.0
                            vutils.save_image(norm_sig, f'{map_path}/{test_i}.png')
                    N_GS, N_sig = gaussians.densify_and_prune(opt.densify_grad_threshold, 0.02, scene.cameras_extent, size_threshold, opt, pipe, scene.model_path, iteration)
                    if opt.viz_select and iteration % 500 == 0:
                        blur_path = f"{scene.model_path}/sigma/blur"
                        os.makedirs(blur_path, exist_ok=True)
                        vutils.save_image(blurred_gt, f'{blur_path}/{iteration}.png')
                        gs_path = f"{scene.model_path}/sigma/gs"
                        os.makedirs(gs_path, exist_ok=True)
                        vutils.save_image(gt_for_blur, f'{gs_path}/{iteration}.png')
                        map_path = f"{scene.model_path}/sigma/map"
                        os.makedirs(map_path, exist_ok=True)
                        norm_sig = sigma_map/gaussians.MAX_SIGMA
                        vutils.save_image(norm_sig, f'{map_path}/{iteration}.png')
                        gt_path = f"{scene.model_path}/sigma/gt"
                        os.makedirs(gt_path, exist_ok=True)
                        vutils.save_image(gt_image, f'{gt_path}/{iteration}.png')
                        map_viz_path = f"{scene.model_path}/sigma/map-viz"
                        os.makedirs(map_viz_path, exist_ok=True)          
                        mask = norm_sig.squeeze(0) >= (opt.sigma_threshold)
                        red_color = torch.tensor([1.0, 0.0, 0.0]).float().cuda().view(3, 1)
                        sig_viz = norm_sig.repeat(3, 1, 1)
                        sig_viz[:, mask] = red_color
                        vutils.save_image(sig_viz, f'{map_viz_path}/{iteration}.png')
                        mask_path = f"{scene.model_path}/sigma/mask"
                        os.makedirs(mask_path, exist_ok=True)
                        vutils.save_image(inv_sharp_mask, f'{mask_path}/{iteration}.png')  
                    if opt.viz_select:
                        save_path = f"{dataset.model_path}/viz/select.log"
                        with open(save_path, "a") as file:
                            file.write(f"{iteration}: {N_GS}, {N_sig}\n")
                    
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
                    
            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                
                
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=list(range(0, op.iterations+1, 1000)))
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
