import pdb

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from tqdm.autonotebook import tqdm
import numpy as np

from model.utils import extract, default
from model.BrownianBridge.base.modules.diffusionmodules.openaimodel import UNetModel
from model.BrownianBridge.base.modules.encoders.modules import SpatialRescaler
# from torchvision.utils import save_image
from runners.utils import get_image_grid, save_single_image
import os
from PIL import Image


class ABridgeModel(nn.Module):
    def __init__(self, model_config):
        super().__init__()
        self.model_config = model_config
        # model hyperparameters
        model_params = model_config.BB.params
        self.num_timesteps = model_params.num_timesteps
        self.mt_type = model_params.mt_type
        self.max_var = model_params.max_var if model_params.__contains__("max_var") else 1
        self.eta = model_params.eta if model_params.__contains__("eta") else 1
        # optional variants / training controls
        self.bridge_variant = model_params.bridge_variant if model_params.__contains__("bridge_variant") else "single"
        self.progressive_training = model_params.progressive_training if model_params.__contains__("progressive_training") else False
        self.max_training_timestep = self.num_timesteps
        # loss and objective
        self.loss_type = model_params.loss_type
        self.objective = model_params.objective

        # UNet
        self.image_size = model_params.UNetParams.image_size
        self.channels = model_params.UNetParams.in_channels  # input channels to UNet (e.g., x_t + y)
        self.img_channels = model_params.UNetParams.out_channels  # output image channels (e.g., 3)
        self.condition_key = model_params.UNetParams.condition_key

        self.denoise_fn = UNetModel(**vars(model_params.UNetParams))

        # optional multi-scale fusion for the bridge
        if self.bridge_variant == "multiscale":
            self.fusion_conv = nn.Conv2d(self.img_channels * 2, self.img_channels, kernel_size=1)

        # optional subject-context scaffolding (not wired by default)
        self.use_subject_context = model_params.use_subject_context if model_params.__contains__("use_subject_context") else False
        if self.use_subject_context:
            max_subjects = model_params.max_subjects if model_params.__contains__("max_subjects") else 1024
            self.subject_embed_dim = model_params.subject_embed_dim if model_params.__contains__("subject_embed_dim") else 16
            self.subject_embedding = nn.Embedding(max_subjects, self.subject_embed_dim)
            self._current_subject_indices = None

        # sampling schedule
        self.skip_sample = model_params.skip_sample
        self.sample_type = model_params.sample_type
        self.sample_step = model_params.sample_step
        self.steps = None
        self.register_schedule()

    def register_schedule(self):
        # Build a descending list of timesteps from T to 1 (no 0 step for ABridge)
        if self.skip_sample:
            if self.sample_type == 'linear':
                steps = torch.linspace(self.num_timesteps, 1, steps=self.sample_step)
                self.steps = steps.long()
            elif self.sample_type == 'cosine':
                steps = np.linspace(start=1, stop=self.num_timesteps, num=self.sample_step)
                steps = (np.cos(steps / self.num_timesteps * np.pi) + 1.) / 2. * self.num_timesteps
                steps = steps[::-1]  # ensure descending
                self.steps = torch.from_numpy(steps).long()
            else:
                raise NotImplementedError
        else:
            self.steps = torch.arange(self.num_timesteps, 0, -1)

    def apply(self, weight_init):
        self.denoise_fn.apply(weight_init)
        return self

    def get_parameters(self):
        return self.denoise_fn.parameters()

    def set_max_training_timestep(self, max_t: int):
        """
        Limit the maximum timestep used when sampling t during training.
        Intended to be driven by the runner for progressive curricula.
        """
        max_t = int(max(1, min(self.num_timesteps, max_t)))
        self.max_training_timestep = max_t

    def set_subject_indices(self, indices: torch.Tensor):
        """
        Store current batch subject indices (for future cross-subject context).
        This is scaffolding only; embeddings are not yet used inside the UNet.
        """
        if not self.use_subject_context:
            return
        self._current_subject_indices = indices.long()

    def forward(self, x, y, context=None):
        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context
        b, c, h, w, device, img_size, = *x.shape, x.device, self.image_size
        assert h == img_size and w == img_size, f'height and width of image must be {img_size}'
        max_t = getattr(self, "max_training_timestep", self.num_timesteps)
        max_t = max(1, min(self.num_timesteps, int(max_t)))
        t = torch.randint(0, max_t, (b,), device=device).long()
        return self.p_losses(x, y, context, t)

    def p_losses(self, x0, y, context, t, noise=None):
        """
        model loss
        :param x0:  x_ori, E(x_ori) = x0
        :param y:  y_ori, E(y_ori) = y
        :param y_ori: original source domain image
        :param t: timestep
        :param noise: Standard Gaussian Noise
        :return: loss
        """
        b, c, h, w = x0.shape
        noise = default(noise, lambda: torch.randn_like(x0))
        noise2 = torch.randn_like(noise)


        x_t, objective = self.q_sample(x0, y, t, noise)
        objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
        
        if self.loss_type == 'l1':
            recloss = (objective - objective_recon).abs().mean()
            # noise_loss = (objective2 - objective_noise).abs().mean()
        elif self.loss_type == 'l2':
            recloss = F.mse_loss(objective, objective_recon)
            # noise_loss = F.mse_loss(noise2, objective_noise)
        else:
            raise NotImplementedError()

        x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon)
        log_dict = {
            "loss": recloss,
            "x0_recon": x0_recon
        }
        return recloss, log_dict
    
    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, kernel_size=2, stride=2, padding=0)

    def _upsample(self, x: torch.Tensor, size) -> torch.Tensor:
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def attention_fusion(self, x_low_up: torch.Tensor, x_high: torch.Tensor) -> torch.Tensor:
        """
        Fuse low- and high-frequency bridge outputs.
        If a learned fusion conv is available, use it; otherwise, simple averaging.
        """
        if hasattr(self, "fusion_conv"):
            fused = torch.cat([x_low_up, x_high], dim=1)
            return self.fusion_conv(fused)
        return 0.5 * (x_low_up + x_high)

    def q_sample_multiscale(self, x0, y, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x0))
        T = torch.full((x0.shape[0],), self.num_timesteps, device=x0.device, dtype=torch.long)
        m_t = (t / T).unsqueeze(1).unsqueeze(2).unsqueeze(3)
        B_t = (1 - m_t) * (torch.sqrt(m_t / (1 - m_t)))

        # High-frequency branch at full resolution
        x_t_high = ((1. - m_t) * x0) + (m_t * y) + (B_t * noise)

        # Low-frequency branch at downsampled resolution
        x0_low = self._downsample(x0)
        y_low = self._downsample(y)
        noise_low = self._downsample(noise)
        x_t_low = ((1. - m_t) * x0_low) + (m_t * y_low) + (B_t * noise_low)
        x_t_low_up = self._upsample(x_t_low, size=x0.shape[2:])

        x_t = self.attention_fusion(x_t_low_up, x_t_high)

        if self.objective == 'grad':
            objective = x_t - x0
        elif self.objective == 'noise':
            objective = noise
        elif self.objective == 'ysubx':
            objective = y - x0
        else:
            raise NotImplementedError()
        return x_t, objective

    def q_sample(self, x0, y, t, noise=None):
        # If enabled, use multi-scale bridge; otherwise fall back to the original single-scale version.
        if getattr(self, "bridge_variant", "single") == "multiscale":
            return self.q_sample_multiscale(x0, y, t, noise)

        noise = default(noise, lambda: torch.randn_like(x0))
        T = torch.full((x0.shape[0],), self.num_timesteps, device=x0.device, dtype=torch.long)
        m_t = (t/T).unsqueeze(1).unsqueeze(2).unsqueeze(3)
        B_t = (1-m_t)*(torch.sqrt(m_t/(1-m_t)))
        x_t = ((1. - m_t) * x0) + (m_t * y) + (B_t * noise)
        if self.objective == 'grad':
            # Objective  is: x_t - x0 - epsilon_theta(x_t, t)
            objective = x_t - x0
        elif self.objective == 'noise':
            objective = noise
        elif self.objective == 'ysubx':
            objective = y - x0
        else:
            raise NotImplementedError()
        # First element is x_t and second should be objective 
        return (x_t, objective)
    
    def predict_x0_from_objective(self, x_t, y, t, objective_recon):
        if self.objective == 'grad':
            x0_recon = x_t - objective_recon
        elif self.objective == 'noise':
            T = torch.full((x_t.shape[0],), self.num_timesteps, device=x_t.device, dtype=torch.long)
            m_t = (t/T).unsqueeze(1).unsqueeze(2).unsqueeze(3)
            B_t = (1-m_t)*(torch.sqrt(m_t/(1-m_t)))
            x0_recon = (x_t - B_t * objective_recon - m_t * y) / (1 - m_t)
        else:
            raise NotImplementedError
        return x0_recon

    @torch.no_grad()
    def q_sample_loop(self, x0, y):
        imgs = [x0]
        for i in tqdm(range(self.num_timesteps), desc='q sampling loop', total=self.num_timesteps):
            t = torch.full((y.shape[0],), i, device=x0.device, dtype=torch.long)
            img, _ = self.q_sample(x0, y, t)
            imgs.append(img)
        return imgs

    @torch.no_grad()
    def p_sample(self, x_t, y, context, i, clip_denoised=False):
        b, *_, device = *x_t.shape, x_t.device
        if self.steps[i] == 1:
            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
            objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
            x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
            if clip_denoised:
                x0_recon.clamp_(-1., 1.)
            # save_image(x0_recon, f'./results/image_{i}.png')

            return x0_recon, x0_recon
        else:
            t = torch.full((x_t.shape[0],), self.steps[i], device=x_t.device, dtype=torch.long)
            # n_t = torch.full((x_t.shape[0],), self.steps[i+1], device=x_t.device, dtype=torch.long)

            objective_recon = self.denoise_fn(x_t, timesteps=t, context=context)
            x0_recon = self.predict_x0_from_objective(x_t, y, t, objective_recon=objective_recon)
            if clip_denoised:
                x0_recon.clamp_(-1., 1.)

            noise = torch.randn_like(x_t)
            t = t.unsqueeze(1).unsqueeze(2).unsqueeze(3) #self.steps[i]
            x_t_menus_1 = x_t - 1 / t * objective_recon - 1 / self.num_timesteps ** 0.5 * noise
            # save image x_t_menus_1
            if i==0:
                grid_size = 4
                image_grid = get_image_grid(x0_recon, grid_size, to_normal=True)
                im = Image.fromarray(image_grid)
                im.save(os.path.join("results", 'x0_recon.png'))
            
            return x_t_menus_1, x0_recon
        

    @torch.no_grad()
    def p_sample_loop(self, y, context=None, clip_denoised=True, sample_mid_step=False):
        if self.condition_key == "nocond":
            context = None
        else:
            context = y if context is None else context

        if sample_mid_step:
            imgs, one_step_imgs = [y], []
            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
                img, x0_recon = self.p_sample(x_t=imgs[-1], y=y, context=context, i=i, clip_denoised=clip_denoised)
                imgs.append(img)
                one_step_imgs.append(x0_recon)
            return imgs, one_step_imgs
        else:
            img = y
            for i in tqdm(range(len(self.steps)), desc=f'sampling loop time step', total=len(self.steps)):
                img, _ = self.p_sample(x_t=img, y=y, context=context, i=i, clip_denoised=clip_denoised)
            return img   
         
    @torch.no_grad()
    def sample(self, y, context=None, clip_denoised=True, sample_mid_step=False):
        return self.p_sample_loop(y, context, clip_denoised, sample_mid_step)


class ResidualRefinementNet(nn.Module):
    """
    Lightweight residual refinement network operating in image space.
    Used by ABridgeHybridModel to sharpen ABridge reconstructions.
    """

    def __init__(self, in_channels: int, out_channels: int, hidden_channels: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ABridgeHybridModel(ABridgeModel):
    """
    Hybrid variant of ABridge:
      - Uses the standard ABridge Brownian bridge objective.
      - Adds a small residual refinement head on top of x0_recon and y.
    """

    def __init__(self, model_config):
        super().__init__(model_config)
        model_params = model_config.BB.params
        self.hybrid_loss_weight = model_params.hybrid_loss_weight if model_params.__contains__("hybrid_loss_weight") else 0.5
        # refinement takes concatenated (y, x0_recon) in image space
        refine_in_channels = self.img_channels * 2
        self.refine_net = ResidualRefinementNet(refine_in_channels, self.img_channels)

    def get_parameters(self):
        # include both denoiser and refinement head
        return list(self.denoise_fn.parameters()) + list(self.refine_net.parameters())

    def p_losses(self, x0, y, context, t, noise=None):
        # base ABridge loss and reconstruction
        base_loss, log_dict = super().p_losses(x0, y, context, t, noise)
        x0_recon = log_dict.get("x0_recon", None)
        if x0_recon is None:
            return base_loss, log_dict

        # residual refinement on top of (y, x0_recon)
        refine_input = torch.cat([y, x0_recon], dim=1)
        delta = self.refine_net(refine_input)
        x0_hybrid = x0_recon + delta

        hybrid_loss = F.l1_loss(x0_hybrid, x0)
        total_loss = base_loss + self.hybrid_loss_weight * hybrid_loss

        log_dict["loss_hybrid"] = hybrid_loss
        log_dict["x0_hybrid"] = x0_hybrid
        log_dict["loss"] = total_loss
        return total_loss, log_dict
