import os
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from utils.general_utils import rotation_to_quaternion, quaternion_multiply, pcast_i16_to_f32
from utils.sh_utils import RGB2SH, eval_sh
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from simple_knn._C import distCUDA2
from arguments import OptimizationParams
from tqdm import tqdm
from einops import rearrange, reduce, repeat
from diff_gaussian_rasterization._C import kmeans_cuda
from collections import OrderedDict


class Codebook():
    def __init__(self, ids, centers):
        self.ids = ids
        self.centers = centers

    def evaluate(self):
        return self.centers[self.ids.flatten().long()]


def generate_codebook(values, inverse_activation_fn=lambda x: x, num_clusters=256, tol=0.0001):
    shape = values.shape
    values = values.flatten().view(-1, 1)
    centers = values[torch.randint(values.shape[0], (num_clusters, 1), device="cuda").squeeze()].view(-1,1)

    ids, centers = kmeans_cuda(values, centers.squeeze(), tol, 500)
    ids = ids.byte().squeeze().view(shape)
    centers = centers.view(-1,1)

    return Codebook(ids.cuda(), inverse_activation_fn(centers.cuda()))


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.normal_activation = lambda x: torch.nn.functional.normalize(x, dim=-1, eps=1e-3)
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

        if self.use_phong:
            self.offset_color_activation = torch.sigmoid
            self.inverse_offset_color_activation = inverse_sigmoid
            self.diffuse_factor_activation = torch.sigmoid
            self.shininess_activation = torch.sigmoid
            self.ambient_activation = torch.sigmoid
            self.specular_factor_activation = torch.sigmoid

    def __init__(self, sh_degree: int, render_type='render'):
        self.render_type = render_type
        self.use_phong = render_type in ['phong']
        self.active_sh_degree = 0
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._normal = torch.empty(0)
        self._shs_dc = torch.empty(0)
        self._shs_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._scaling_q = torch.empty(0)
        self._rotation = torch.empty(0)
        self._rotation_q = torch.empty(0)
        self._opacity = torch.empty(0)
        self._emission = torch.empty(0)  # emission color for deployment
        self._semantic_id = torch.empty(0, dtype=torch.int16, device="cuda")
        self.semantic_label = -1
        self.use_emission = (render_type == 'emission')
        self.max_radii2D = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.normal_gradient_accum = torch.empty(0)
        self.denom = torch.empty(0)
        self.optimizer = None
        self.percent_dense = 0
        self.spatial_lr_scale = 0

        self.setup_functions()
        self.transform = {}
        if self.use_phong:
            self.palette_color = torch.empty(0)
            self._offset_color = torch.empty(0)
            self._diffuse_factor = torch.empty(0)
            self._shininess = torch.empty(0)
            self._ambient_factor = torch.empty(0)
            self._specular_factor = torch.empty(0)
            self._codebook_dict = None

        self._num_GSs_TF = [-1]

    def set_num_GSs_TF(self, num_GSs_TF):
        self._num_GSs_TF = num_GSs_TF

    def _resolve_semantic_ids(self, count):
        if self._semantic_id.numel() == count:
            return self._semantic_id.detach().cpu().numpy().astype(np.int16).reshape(-1, 1)
        return np.full((count, 1), self.semantic_label, dtype=np.int16)

    @torch.no_grad()
    def set_transform(self, rotation=None, center=None, scale=None, offset=None, transform=None):
        if transform is not None:
            scale = transform[:3, :3].norm(dim=-1)
            self._scaling.data = self.scaling_inverse_activation(self.get_scaling * scale)
            xyz_homo = torch.cat([self._xyz.data, torch.ones_like(self._xyz[:, :1])], dim=-1)
            self._xyz.data = (xyz_homo @ transform.T)[:, :3]
            rotation = transform[:3, :3] / scale[:, None]
            self._normal.data = self._normal.data @ rotation.T
            rotation_q = rotation_to_quaternion(rotation[None])
            self._rotation.data = quaternion_multiply(rotation_q, self._rotation.data)
            return

        if center is not None:
            self._xyz.data = self._xyz.data - center
        if rotation is not None:
            self._xyz.data = (self._xyz.data @ rotation.T)
            self._normal.data = self._normal.data @ rotation.T
            rotation_q = rotation_to_quaternion(rotation[None])
            self._rotation.data = quaternion_multiply(rotation_q, self._rotation.data)
        if scale is not None:
            self._xyz.data = self._xyz.data * scale
            self._scaling.data = self.scaling_inverse_activation(self.get_scaling * scale)
        if offset is not None:
            self._xyz.data = self._xyz.data + offset

    def capture(self):
        captured_list = [
            self.active_sh_degree,
            self._xyz, self._normal,
            self._shs_dc, self._shs_rest,
            self._scaling, self._rotation, self._opacity,
            self.max_radii2D,
            self.xyz_gradient_accum, self.normal_gradient_accum,
            self.denom, self.optimizer.state_dict(),
            self.spatial_lr_scale,
        ]
        if self.use_phong:
            captured_list.extend([
                self._offset_color, self._diffuse_factor,
                self._shininess, self._ambient_factor, self._specular_factor
            ])
        return captured_list

    def restore(self, model_args, training_args, is_training=False, restore_optimizer=True):
        (self.active_sh_degree,
         self._xyz, self._normal,
         self._shs_dc, self._shs_rest,
         self._scaling, self._rotation, self._opacity,
         self.max_radii2D,
         xyz_gradient_accum, normal_gradient_accum,
         denom, opt_dict, self.spatial_lr_scale) = model_args[:14]
        if len(model_args) > 14 and self.use_phong:
            (self._offset_color, self._diffuse_factor,
             self._shininess, self._ambient_factor, self._specular_factor) = model_args[14:]

        if is_training:
            self.training_setup(training_args)
            self.xyz_gradient_accum = xyz_gradient_accum
            self.normal_gradient_accum = normal_gradient_accum
            self.denom = denom
            if restore_optimizer:
                try:
                    self.optimizer.load_state_dict(opt_dict)
                except:
                    pass

    @property
    def get_num_GSs_TF(self):
        return self._num_GSs_TF

    @property
    def get_gaussian_nums(self):
        return self._xyz.shape[0]

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_diffuse_factor(self):
        return self._diffuse_factor

    @property
    def get_shininess(self):
        return self.shininess_activation(self._shininess) * 50

    @property
    def get_ambient_factor(self):
        return self._ambient_factor

    @property
    def get_specular_factor(self):
        return self.specular_factor_activation(self._specular_factor) * 5

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_normal(self):
        return self.normal_activation(self._normal)

    @property
    def get_shs(self):
        shs_dc = self._shs_dc
        shs_rest = self._shs_rest
        return torch.cat((shs_dc, shs_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_palette_color(self):
        return self.palette_color

    @property
    def get_offset_color(self):
        return self.offset_color_activation(self._offset_color)

    def get_by_names(self, names):
        if len(names) == 0:
            return None
        fs = []
        for name in names:
            fs.append(getattr(self, "get_" + name))
        return torch.cat(fs, dim=1)

    def split_by_names(self, features, names):
        results = {}
        last_idx = 0
        for name in names:
            current_shape = getattr(self, "_" + name).shape[1]
            results[name] = features[last_idx:last_idx + current_shape]
            last_idx += getattr(self, "_" + name).shape[1]
        return results

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(self.get_scaling, scaling_modifier, self.get_rotation)

    def get_inverse_covariance(self, scaling_modifier=1):
        return self.covariance_activation(1 / self.get_scaling, 1 / scaling_modifier, self.get_rotation)

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    @property
    def attribute_names(self):
        attribute_names = ['xyz', 'normal', 'shs_dc', 'shs_rest', 'scaling', 'rotation', 'opacity']
        if self.use_phong:
            attribute_names.extend(['offset_color', 'diffuse_factor', 'shininess', "ambient_factor", "specular_factor"])
        return attribute_names

    @classmethod
    def create_from_gaussians(cls, gaussians_list, dataset):
        assert len(gaussians_list) > 0
        sh_degree = max(g.max_sh_degree for g in gaussians_list)
        gaussians = GaussianModel(sh_degree=sh_degree, render_type=gaussians_list[0].render_type)
        attribute_names = gaussians.attribute_names
        num_GSs_TF = [g.get_gaussian_nums for g in gaussians_list]
        for attribute_name in attribute_names:
            setattr(gaussians, "_" + attribute_name,
                    nn.Parameter(torch.cat([getattr(g, "_" + attribute_name).data for g in gaussians_list],
                                           dim=0).requires_grad_(True)))
        gaussians.set_num_GSs_TF(num_GSs_TF)
        return gaussians

    def create_from_ckpt(self, checkpoint_path, restore_optimizer=False):
        (model_args, first_iter) = torch.load(checkpoint_path)

        (self.active_sh_degree,
         self._xyz, self._normal,
         self._shs_dc, self._shs_rest,
         self._scaling, self._rotation, self._opacity,
         self.max_radii2D,
         xyz_gradient_accum, normal_gradient_accum,
         denom, opt_dict, self.spatial_lr_scale) = model_args[:14]

        self.xyz_gradient_accum = xyz_gradient_accum
        self.normal_gradient_accum = normal_gradient_accum
        self.denom = denom
        self._semantic_id = torch.full(
            (self._xyz.shape[0],), self.semantic_label, dtype=torch.int16, device="cuda"
        )

        if self.use_phong:
            if len(model_args) > 14:
                (self._offset_color, self._diffuse_factor,
                 self._shininess, self._ambient_factor, self._specular_factor) = model_args[14:]
            else:
                self._offset_color = nn.Parameter(torch.zeros_like(self._xyz).requires_grad_(True))
                self._diffuse_factor = nn.Parameter((torch.zeros_like(self._xyz[..., :1])).requires_grad_(True))
                self._shininess = nn.Parameter(torch.ones_like(self._xyz[..., :1]).requires_grad_(True))
                self._ambient_factor = nn.Parameter(torch.zeros_like(self._xyz[..., :1]).requires_grad_(True))
                self._specular_factor = nn.Parameter((torch.zeros_like(self._xyz[..., :1])).requires_grad_(True))

        if restore_optimizer:
            try:
                self.optimizer.load_state_dict(opt_dict)
            except:
                print("Not loading optimizer state_dict!")

        return first_iter

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_normal = torch.tensor(np.asarray(pcd.normals)).float().cuda()
        fused_color = torch.tensor(np.asarray(pcd.colors)).float().cuda()
        shs = torch.zeros((fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().cuda()
        shs[:, :3, 0] = RGB2SH(fused_color)
        shs[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()), 0.0000001)
        scales = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 3)
        rots = torch.zeros((fused_point_cloud.shape[0], 4), device="cuda")
        rots[:, 0] = 1

        opacities = inverse_sigmoid(0.1 * torch.ones((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda"))

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._normal = nn.Parameter(fused_normal.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._scaling = nn.Parameter(scales.requires_grad_(True))
        self._opacity = nn.Parameter(opacities.requires_grad_(True))
        self._shs_dc = nn.Parameter(shs[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._shs_rest = nn.Parameter(shs[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._semantic_id = torch.full(
            (fused_point_cloud.shape[0],), self.semantic_label, dtype=torch.int16, device="cuda"
        )
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        if self.use_phong:
            offset_color = torch.zeros_like(fused_point_cloud)
            diffuse_factor = torch.zeros((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda")
            shininess = torch.zeros((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda")
            ambient = torch.zeros((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda")
            specular = torch.zeros((fused_point_cloud.shape[0], 1), dtype=torch.float, device="cuda")

            self._offset_color = nn.Parameter(offset_color.requires_grad_(True))
            self._diffuse_factor = nn.Parameter(diffuse_factor.requires_grad_(True))
            self._shininess = nn.Parameter(shininess.requires_grad_(True))
            self._ambient_factor = nn.Parameter(ambient.requires_grad_(True))
            self._specular_factor = nn.Parameter(specular.requires_grad_(True))

    # ─── Emission Model Methods ─────────────────────────────────────
    def init_emission_from_sh(self):
        """Initialize emission color from SH DC (Stage 1 → Stage 2 transition)."""
        with torch.no_grad():
            C0 = 0.28209479177387814
            sh_dc = self._shs_dc[:, 0, :]  # [N, 3]
            emission = (sh_dc * C0 + 0.5).clamp(0, 1)
        self._emission = nn.Parameter(emission.contiguous())
        print(f"[Emission] Initialized {self._emission.shape[0]} emission values from SH DC")

    def training_setup_emission(self, training_args: OptimizationParams):
        """Rebuild optimizer for emission stage: only emission + normal + opacity."""
        self._xyz.requires_grad_(False)
        self._scaling.requires_grad_(False)
        self._rotation.requires_grad_(False)
        self._shs_dc.requires_grad_(False)
        self._shs_rest.requires_grad_(False)
        if self.use_phong:
            for p in [self._offset_color, self._diffuse_factor,
                      self._shininess, self._ambient_factor, self._specular_factor]:
                if p.numel() > 0:
                    p.requires_grad_(False)

        l = [
            {'params': [self._emission], 'lr': training_args.emission_lr, 'name': 'emission'},
            {'params': [self._normal], 'lr': training_args.normal_lr, 'name': 'normal'},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, 'name': 'opacity'},
        ]
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.normal_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        print(f"[Emission] Optimizer rebuilt: emission({training_args.emission_lr}), "
              f"normal({training_args.normal_lr}), opacity({training_args.opacity_lr})")

    def save_ply_unity(self, path):
        """Export PLY with 252 bytes/vertex, byte-aligned to Unity InputSplatData."""
        mkdir_p(os.path.dirname(path))
        C0 = 0.28209479177387814
        n_pts = self._xyz.shape[0]

        xyz = self._xyz.detach().cpu().numpy()
        normal = self._normal.detach().cpu().numpy()
        opacity = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        # Emission → SH DC encoding (round-trips exactly through Unity's SH_C0 transform)
        if self._emission.numel() > 0:
            emission = self._emission.detach().clamp(0, 1).cpu().numpy()
        else:
            emission = self._shs_dc.detach()[:, 0, :].cpu().numpy() * C0 + 0.5

        sh_dc = (emission - 0.5) / C0
        sh_rest = np.zeros((n_pts, 45), dtype=np.float32)

        # Field names aligned to Unity InputSplatData (pos→nor→dc→sh_rest→opa→scl→rot→layer)
        attr_names = (['x', 'y', 'z', 'nx', 'ny', 'nz',
                       'f_dc_0', 'f_dc_1', 'f_dc_2'] +
                      [f'f_rest_{i}' for i in range(45)] +
                      ['opacity', 'scale_0', 'scale_1', 'scale_2',
                       'rot_0', 'rot_1', 'rot_2', 'rot_3'])
        dtype = [(name, 'f4') for name in attr_names]
        dtype.append(('semantic_id', 'i4'))  # int32 to match Unity's int layer

        sem = self._resolve_semantic_ids(n_pts).astype(np.int32)
        data = np.concatenate([xyz, normal, sh_dc, sh_rest,
                               opacity, scale, rotation, sem], axis=1)

        elements = np.empty(n_pts, dtype=dtype)
        elements[:] = list(map(tuple, data))
        PlyData([PlyElement.describe(elements, 'vertex')]).write(path)
        print(f"[Emission] Saved Unity-aligned PLY: {path} ({n_pts} splats, 252 bytes/vertex)")
    # ─── End Emission Model Methods ──────────────────────────────────

    def training_setup(self, training_args: OptimizationParams):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.normal_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._normal], 'lr': training_args.normal_lr, "name": "normal"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._shs_dc], 'lr': training_args.sh_lr, "name": "f_dc"},
            {'params': [self._shs_rest], 'lr': training_args.sh_lr / 20.0, "name": "f_rest"}
        ]

        if self.use_phong:
            l.extend([
                {'params': [self._offset_color], 'lr': training_args.offset_color_lr, "name": "offset_color"},
                {'params': [self._diffuse_factor], 'lr': training_args.diffuse_factor_lr, "name": "diffuse_factor"},
                {'params': [self._shininess], 'lr': training_args.shininess_lr, "name": "shininess"},
                {'params': [self._ambient_factor], 'lr': training_args.ambient_lr, "name": "ambient_factor"},
                {'params': [self._specular_factor], 'lr': training_args.specular_lr, "name": "specular_factor"},
            ])
        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(lr_init=training_args.position_lr_init * self.spatial_lr_scale,
                                                    lr_final=training_args.position_lr_final * self.spatial_lr_scale,
                                                    lr_delay_mult=training_args.position_lr_delay_mult,
                                                    max_steps=training_args.position_lr_max_steps)

    def step(self):
        self.optimizer.step()
        self.optimizer.zero_grad()

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group['lr'] = lr
                return lr

    def construct_list_of_attributes(self):
        l = ['x', 'y', 'z']
        if not self.use_phong:
            for i in range(self._shs_dc.shape[1] * self._shs_dc.shape[2]):
                l.append('f_dc_{}'.format(i))
            for i in range(self._shs_rest.shape[1] * self._shs_rest.shape[2]):
                l.append('f_rest_{}'.format(i))
        l.append('opacity')
        for i in range(self._normal.shape[1]):
            l.append('normal_{}'.format(i))
        for i in range(self._scaling.shape[1]):
            l.append('scale_{}'.format(i))
        for i in range(self._rotation.shape[1]):
            l.append('rot_{}'.format(i))
        if self.use_phong:
            for i in range(self._offset_color.shape[1]):
                l.append('offset_color_{}'.format(i))
            l.append('diffuse_factor')
            l.append('shininess')
            l.append('ambient_factor')
            l.append('specular_factor')
        return l

    def my_save_ply(self, path, quantised=False, half_float=False):
        float_type = 'int16' if half_float else 'f4'
        attribute_type = 'u1' if quantised else float_type
        mkdir_p(os.path.dirname(path))
        elements_list = []

        if quantised:
            if self._codebook_dict is None:
                print("Clustering codebook missing. Returning without saving")
                return

            opacity = self._codebook_dict["opacity"].ids
            scaling = self._codebook_dict["scaling"].ids
            normal = self._codebook_dict["normal"].ids
            rot = torch.cat((self._codebook_dict["rotation_re"].ids,
                            self._codebook_dict["rotation_im"].ids), dim=1)
            offset_color = self._codebook_dict["offset_color"].ids
            diffuse_factor = self._codebook_dict["diffuse_factor"].ids
            shininess = self._codebook_dict["shininess"].ids
            ambient_factor = self._codebook_dict["ambient_factor"].ids
            specular_factor = self._codebook_dict["specular_factor"].ids

            dtype_full = [(k, float_type) for k in self._codebook_dict.keys()]
            codebooks = np.empty(256, dtype=dtype_full)

            centers_numpy_list = [v.centers.detach().cpu().numpy() for v in self._codebook_dict.values()]

            if half_float:
                for i in range(len(centers_numpy_list)):
                    centers_numpy_list[i] = np.cast[np.float16](centers_numpy_list[i]).view(dtype=np.int16)

            codebooks[:] = list(map(tuple, np.concatenate([ar for ar in centers_numpy_list], axis=1)))

        else:
            normal = self._normal
            opacity = self._opacity
            scaling = self._scaling
            rot = self._rotation
            offset_color = self._offset_color
            diffuse_factor = self._diffuse_factor
            shininess = self._shininess
            ambient_factor = self._ambient_factor
            specular_factor = self._specular_factor

        if half_float:
            xyz = self._xyz.detach().cpu().half().view(dtype=torch.int16).numpy()
        else:
            xyz = self._xyz.detach().cpu().numpy()

        opacities = opacity.detach().cpu().numpy()
        scaling = scaling.detach().cpu().numpy()
        normal = normal.detach().cpu().numpy()
        rotation = rot.detach().cpu().numpy()
        offset_color = offset_color.detach().cpu().numpy()
        diffuse_factor = diffuse_factor.detach().cpu().numpy()
        shininess = shininess.detach().cpu().numpy()
        ambient_factor = ambient_factor.detach().cpu().numpy()
        specular_factor = specular_factor.detach().cpu().numpy()

        dtype_full = [(attribute, float_type)
                        if attribute in ['x', 'y', 'z'] else (attribute, attribute_type)
                        for attribute in self.construct_list_of_attributes()]
        dtype_full.append(("semantic_id", "i2"))
        gaussian_nums = xyz.shape[0]
        elements = np.empty(gaussian_nums, dtype=dtype_full)
        semantic_ids = self._resolve_semantic_ids(gaussian_nums)
        attributes = np.concatenate((xyz, opacities, normal, scaling, rotation, offset_color, diffuse_factor, shininess, ambient_factor, specular_factor, semantic_ids), axis=1)
        elements[:] = list(map(tuple, attributes))
        elements_list.append(PlyElement.describe(elements, f'gaussians'))

        if quantised:
            elements_list.append(PlyElement.describe(codebooks, f'codebook_centers'))
        PlyData(elements_list).write(path)

    def _parse_codebook(self, vertex_group, float_type, attribute_type, max_coeffs_num,
                        quantised, half_precision, codebook_centers_torch=None):
        num_primitives = vertex_group.count

        xyz = np.stack((np.asarray(vertex_group["x"], dtype=float_type),
                        np.asarray(vertex_group["y"], dtype=float_type),
                        np.asarray(vertex_group["z"], dtype=float_type)), axis=1)

        opacity = np.asarray(vertex_group["opacity"], dtype=attribute_type)[..., np.newaxis]

        def stack_vector_attribute(name, count):
            return np.stack([np.asarray(vertex_group[f"{name}_{i}"], dtype=attribute_type)
                            for i in range(count)], axis=1)

        scaling = stack_vector_attribute("scale", 3)
        normal = stack_vector_attribute("normal", 3)
        rotation = stack_vector_attribute("rot", 4)
        offset_color = stack_vector_attribute("offset_color", 3)
        diffuse_factor = np.asarray(vertex_group["diffuse_factor"], dtype=attribute_type)[..., np.newaxis]
        shininess = np.asarray(vertex_group["shininess"], dtype=attribute_type)[..., np.newaxis]
        ambient_factor = np.asarray(vertex_group["ambient_factor"], dtype=attribute_type)[..., np.newaxis]
        specular_factor = np.asarray(vertex_group["specular_factor"], dtype=attribute_type)[..., np.newaxis]

        xyz = torch.from_numpy(xyz).cuda()
        if half_precision:
            xyz = pcast_i16_to_f32(xyz)

        opacity = torch.from_numpy(opacity).cuda()
        scaling = torch.from_numpy(scaling).cuda()
        rotation = torch.from_numpy(rotation).cuda()
        normal = torch.from_numpy(normal).cuda()
        offset_color = torch.from_numpy(offset_color).cuda()
        diffuse_factor = torch.from_numpy(diffuse_factor).cuda()
        shininess = torch.from_numpy(shininess).cuda()
        ambient_factor = torch.from_numpy(ambient_factor).cuda()
        specular_factor = torch.from_numpy(specular_factor).cuda()

        if quantised:
            opacity = codebook_centers_torch['opacity'][opacity.long()]
            scaling = codebook_centers_torch['scaling'][scaling.view(num_primitives*3).long()].view(num_primitives, 3)
            normal = codebook_centers_torch['normal'][normal.view(num_primitives*3).long()].view(num_primitives, 3)
            rotation = torch.cat((
                codebook_centers_torch['rotation_re'][rotation[:, 0:1].long()],
                codebook_centers_torch['rotation_im'][rotation[:, 1:].reshape(num_primitives*3).long()].view(num_primitives,3)
                ), dim=1)
            offset_color = codebook_centers_torch['offset_color'][offset_color.view(num_primitives*3).long()].view(num_primitives, 3)
            diffuse_factor = codebook_centers_torch['diffuse_factor'][diffuse_factor.long()]
            shininess = codebook_centers_torch['shininess'][shininess.long()]
            ambient_factor = codebook_centers_torch['ambient_factor'][ambient_factor.long()]
            specular_factor = codebook_centers_torch['specular_factor'][specular_factor.long()]

        return {'xyz': xyz, 'normal': normal, 'opacity': opacity, 'scaling': scaling,
                'rotation': rotation, 'offset_color': offset_color, 'diffuse_factor': diffuse_factor,
                'shininess': shininess, 'ambient_factor': ambient_factor, 'specular_factor': specular_factor}

    def my_load_ply(self, path, half_float=False, quantised=False):
        plydata = PlyData.read(path)

        float_type = 'int16' if half_float else 'f4'
        attribute_type = 'u1' if quantised else float_type
        max_coeffs_num = (self.max_sh_degree+1)**2 - 1

        codebook_centers_torch = None
        if quantised:
            codebook_centers = plydata.elements[-1]
            codebook_centers_torch = OrderedDict()

            for key in ['opacity', 'scaling', 'normal', 'rotation_re', 'rotation_im',
                        'offset_color', 'diffuse_factor', 'shininess', 'ambient_factor', 'specular_factor']:
                codebook_centers_torch[key] = torch.from_numpy(np.asarray(codebook_centers[key], dtype=float_type)).cuda()

            if half_float:
                for k, v in codebook_centers_torch.items():
                    codebook_centers_torch[k] = pcast_i16_to_f32(v)

        attribues_dict = self._parse_codebook(plydata.elements[0], float_type, attribute_type,
                                              max_coeffs_num, quantised, half_float, codebook_centers_torch)

        self._xyz = nn.Parameter(attribues_dict['xyz'].requires_grad_(True))
        self._normal = nn.Parameter(attribues_dict['normal'].requires_grad_(True))
        self._opacity = nn.Parameter(attribues_dict['opacity'].requires_grad_(True))
        self._scaling = nn.Parameter(attribues_dict['scaling'].requires_grad_(True))
        self._rotation = nn.Parameter(attribues_dict['rotation'].requires_grad_(True))
        self._offset_color = nn.Parameter(attribues_dict['offset_color'].requires_grad_(True))
        self._diffuse_factor = nn.Parameter(attribues_dict['diffuse_factor'].requires_grad_(True))
        self._shininess = nn.Parameter(attribues_dict['shininess'].requires_grad_(True))
        self._ambient_factor = nn.Parameter(attribues_dict['ambient_factor'].requires_grad_(True))
        self._specular_factor = nn.Parameter(attribues_dict['specular_factor'].requires_grad_(True))

        self._shs_dc = nn.Parameter(torch.zeros(
            (attribues_dict['xyz'].shape[0], 1, 3), dtype=torch.float, device="cuda").contiguous().requires_grad_(True))
        self._shs_rest = nn.Parameter(torch.zeros(
            (attribues_dict['xyz'].shape[0], (self.active_sh_degree+1)**2-1, 3), dtype=torch.float, device="cuda").contiguous().requires_grad_(True))
        try:
            semantic_ids = np.asarray(plydata.elements[0]["semantic_id"]).astype(np.int16)
            self.semantic_label = int(semantic_ids[0]) if semantic_ids.size > 0 else self.semantic_label
            self._semantic_id = torch.tensor(semantic_ids, dtype=torch.int16, device="cuda")
        except (ValueError, KeyError):
            self._semantic_id = torch.full(
                (attribues_dict['xyz'].shape[0],), self.semantic_label, dtype=torch.int16, device="cuda"
            )
        self.active_sh_degree = self.max_sh_degree

    def load_ply(self, path):
        plydata = PlyData.read(path)

        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])), axis=1)
        normal = np.stack((np.asarray(plydata.elements[0]["nx"]),
                           np.asarray(plydata.elements[0]["ny"]),
                           np.asarray(plydata.elements[0]["nz"])), axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]
        try:
            semantic_ids = np.asarray(plydata.elements[0]["semantic_id"]).astype(np.int16)
            self.semantic_label = int(semantic_ids[0]) if semantic_ids.size > 0 else self.semantic_label
        except (ValueError, KeyError):
            semantic_ids = np.full((xyz.shape[0],), self.semantic_label, dtype=np.int16)

        if not self.use_phong:
            shs_dc = np.zeros((xyz.shape[0], 3, 1))
            shs_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
            shs_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
            shs_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

            extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
            extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split('_')[-1]))

            assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
            shs_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
            for idx, attr_name in enumerate(extra_f_names):
                shs_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
            shs_extra = shs_extra.reshape((shs_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

            self._shs_dc = nn.Parameter(torch.tensor(
                shs_dc, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))
            self._shs_rest = nn.Parameter(torch.tensor(
                shs_extra, dtype=torch.float, device="cuda").transpose(1, 2).contiguous().requires_grad_(True))

        scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
        scale_names = sorted(scale_names, key=lambda x: int(x.split('_')[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
        rot_names = sorted(rot_names, key=lambda x: int(x.split('_')[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True))
        self._normal = nn.Parameter(torch.tensor(normal, dtype=torch.float, device="cuda").requires_grad_(True))
        self._rotation = nn.Parameter(torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True))
        self._scaling = nn.Parameter(torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True))
        self._opacity = nn.Parameter(torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True))
        self._semantic_id = torch.tensor(semantic_ids, dtype=torch.int16, device="cuda")

        self.active_sh_degree = self.max_sh_degree

        if self.use_phong:
            self._shs_dc = nn.Parameter(torch.zeros(
                (xyz.shape[0], 1, 3), dtype=torch.float, device="cuda").contiguous().requires_grad_(True))
            self._shs_rest = nn.Parameter(torch.zeros(
                (xyz.shape[0], (self.active_sh_degree+1)**2-1, 3), dtype=torch.float, device="cuda").contiguous().requires_grad_(True))

            offset_color_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("offset_color")]
            offset_color_names = sorted(offset_color_names, key=lambda x: int(x.split('_')[-1]))
            offset_color = np.zeros((xyz.shape[0], len(offset_color_names)))
            for idx, attr_name in enumerate(offset_color_names):
                offset_color[:, idx] = np.asarray(plydata.elements[0][attr_name])

            diffuse_factor = np.asarray(plydata.elements[0]["diffuse_factor"])[..., np.newaxis]
            shininess = np.asarray(plydata.elements[0]["shininess"])[..., np.newaxis]
            ambient = np.asarray(plydata.elements[0]["ambient_factor"])[..., np.newaxis]
            specular = np.asarray(plydata.elements[0]["specular_factor"])[..., np.newaxis]
            self._offset_color = nn.Parameter(
                torch.tensor(offset_color, dtype=torch.float, device="cuda").requires_grad_(True))
            self._diffuse_factor = nn.Parameter(
                torch.tensor(diffuse_factor, dtype=torch.float, device="cuda").requires_grad_(True))
            self._shininess = nn.Parameter(torch.tensor(shininess, dtype=torch.float, device="cuda").requires_grad_(True))
            self._ambient_factor = nn.Parameter(torch.tensor(ambient, dtype=torch.float, device="cuda").requires_grad_(True))
            self._specular_factor = nn.Parameter(torch.tensor(specular, dtype=torch.float, device="cuda").requires_grad_(True))

    def reset_opacity(self):
        opacities_new = inverse_sigmoid(torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01))
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]

                del self.optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter((group["params"][0][mask].requires_grad_(True)))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)

        self._xyz = optimizable_tensors["xyz"]
        self._normal = optimizable_tensors["normal"]
        self._shs_dc = optimizable_tensors["f_dc"]
        self._shs_rest = optimizable_tensors["f_rest"]
        self._opacity = optimizable_tensors["opacity"]
        self._scaling = optimizable_tensors["scaling"]
        self._rotation = optimizable_tensors["rotation"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.normal_gradient_accum = self.normal_gradient_accum[valid_points_mask]
        self.denom = self.denom[valid_points_mask]
        self.max_radii2D = self.max_radii2D[valid_points_mask]

        if self.use_phong:
            self._offset_color = optimizable_tensors["offset_color"]
            self._diffuse_factor = optimizable_tensors["diffuse_factor"]
            self._shininess = optimizable_tensors["shininess"]
            self._ambient_factor = optimizable_tensors["ambient_factor"]
            self._specular_factor = optimizable_tensors["specular_factor"]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group['params'][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del self.optimizer.state[group['params'][0]]

                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                self.optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]

        return optimizable_tensors

    def densification_postfix(self, new_xyz, new_normal, new_shs_dc, new_shs_rest, new_opacities, new_scaling,
                              new_rotation, new_offset_color=None, new_diffuse_factor=None,
                              new_shininess=None, new_ambient_factor=None, new_specular_factor=None):
        d = {"xyz": new_xyz, "normal": new_normal, "rotation": new_rotation,
             "scaling": new_scaling, "opacity": new_opacities, "f_dc": new_shs_dc, "f_rest": new_shs_rest}

        if self.use_phong:
            d.update({
                "offset_color": new_offset_color, "diffuse_factor": new_diffuse_factor,
                "shininess": new_shininess, "ambient_factor": new_ambient_factor,
                "specular_factor": new_specular_factor
            })

        optimizable_tensors = self.cat_tensors_to_optimizer(d)

        self._xyz = optimizable_tensors["xyz"]
        self._normal = optimizable_tensors["normal"]
        self._rotation = optimizable_tensors["rotation"]
        self._scaling = optimizable_tensors["scaling"]
        self._opacity = optimizable_tensors["opacity"]
        self._shs_dc = optimizable_tensors["f_dc"]
        self._shs_rest = optimizable_tensors["f_rest"]

        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.normal_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

        if self.use_phong:
            self._offset_color = optimizable_tensors["offset_color"]
            self._diffuse_factor = optimizable_tensors["diffuse_factor"]
            self._shininess = optimizable_tensors["shininess"]
            self._ambient_factor = optimizable_tensors["ambient_factor"]
            self._specular_factor = optimizable_tensors["specular_factor"]

    def densify_and_split(self, grads, grad_threshold, scene_extent, grads_normal, grad_normal_threshold, N=2):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[:grads.shape[0]] = grads.squeeze()
        padded_grad_normal = torch.zeros((n_init_points), device="cuda")
        padded_grad_normal[:grads_normal.shape[0]] = grads_normal.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask_normal = torch.where(padded_grad_normal >= grad_normal_threshold, True, False)

        selected_pts_mask = torch.logical_or(selected_pts_mask, selected_pts_mask_normal)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask, torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent)

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        means = torch.zeros((stds.size(0), 3), device="cuda")
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.get_xyz[selected_pts_mask].repeat(N, 1)

        new_normal = self._normal[selected_pts_mask].repeat(N, 1)
        new_scaling = self.scaling_inverse_activation(self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N))
        new_rotation = self._rotation[selected_pts_mask].repeat(N, 1)
        new_shs_dc = self._shs_dc[selected_pts_mask].repeat(N, 1, 1)
        new_shs_rest = self._shs_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity = self._opacity[selected_pts_mask].repeat(N, 1)

        args = [new_xyz, new_normal, new_shs_dc, new_shs_rest, new_opacity, new_scaling, new_rotation]
        if self.use_phong:
            args.extend([
                self._offset_color[selected_pts_mask].repeat(N, 1),
                self._diffuse_factor[selected_pts_mask].repeat(N, 1),
                self._shininess[selected_pts_mask].repeat(N, 1),
                self._ambient_factor[selected_pts_mask].repeat(N, 1),
                self._specular_factor[selected_pts_mask].repeat(N, 1),
            ])

        self.densification_postfix(*args)

        prune_filter = torch.cat(
            (selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent, grads_normal, grad_normal_threshold):
        selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
        selected_pts_mask_normal = torch.where(torch.norm(grads_normal, dim=-1) >= grad_normal_threshold, True, False)
        selected_pts_mask = torch.logical_or(selected_pts_mask, selected_pts_mask_normal)
        selected_pts_mask = torch.logical_and(selected_pts_mask,
                                              torch.max(self.get_scaling,
                                                        dim=1).values <= self.percent_dense * scene_extent)

        new_xyz = self._xyz[selected_pts_mask]
        new_normal = self._normal[selected_pts_mask]
        new_shs_dc = self._shs_dc[selected_pts_mask]
        new_shs_rest = self._shs_rest[selected_pts_mask]
        new_opacities = self._opacity[selected_pts_mask]
        new_scaling = self._scaling[selected_pts_mask]
        new_rotation = self._rotation[selected_pts_mask]

        args = [new_xyz, new_normal, new_shs_dc, new_shs_rest, new_opacities, new_scaling, new_rotation]
        if self.use_phong:
            args.extend([
                self._offset_color[selected_pts_mask],
                self._diffuse_factor[selected_pts_mask],
                self._shininess[selected_pts_mask],
                self._ambient_factor[selected_pts_mask],
                self._specular_factor[selected_pts_mask],
            ])

        self.densification_postfix(*args)

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, max_grad_normal):
        grads = self.xyz_gradient_accum / self.denom
        grads_normal = self.normal_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0
        grads_normal[grads_normal.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent, grads_normal, max_grad_normal)
        self.densify_and_split(grads, max_grad, extent, grads_normal, max_grad_normal)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)

        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def prune(self, min_opacity, extent, max_screen_size):
        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(torch.logical_or(prune_mask, big_points_vs), big_points_ws)

        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter, :2], dim=-1,
                                                             keepdim=True)
        self.normal_gradient_accum[update_filter] += torch.norm(
            self.normal_activation(self._normal.grad)[update_filter], dim=-1,
            keepdim=True)
        self.denom[update_filter] += 1

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))

        xyz = self._xyz.detach().cpu().numpy()
        normal = self._normal.detach().cpu().numpy()
        opacities = self._opacity.detach().cpu().numpy()
        scale = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()
        if not self.use_phong:
            sh_dc = self._shs_dc.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            sh_rest = self._shs_rest.detach().transpose(1, 2).flatten(start_dim=1).contiguous().cpu().numpy()
            attributes_list = [xyz, normal, sh_dc, sh_rest, opacities, scale, rotation]
        else:
            attributes_list = [xyz, normal, opacities, scale, rotation]
        if self.use_phong:
            attributes_list.extend([
                self._offset_color.detach().cpu().numpy(),
                self._diffuse_factor.detach().cpu().numpy(),
                self._shininess.detach().cpu().numpy(),
                self._ambient_factor.detach().cpu().numpy(),
                self._specular_factor.detach().cpu().numpy()
            ])

        dtype_full = [(attribute, 'f4') for attribute in self.construct_list_of_attributes()]
        dtype_full.append(("semantic_id", "i2"))

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        semantic_ids = self._resolve_semantic_ids(xyz.shape[0])
        attributes = np.concatenate(attributes_list + [semantic_ids], axis=1)
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(path)

    def produce_clusters(self, num_clusters=256, store_dict_path=None):
        codebook_dict = OrderedDict({})
        codebook_dict["opacity"] = generate_codebook(self.get_opacity.detach(), self.inverse_opacity_activation, num_clusters=num_clusters)
        codebook_dict["scaling"] = generate_codebook(self.get_scaling.detach(), self.scaling_inverse_activation, num_clusters=num_clusters)
        codebook_dict["rotation_re"] = generate_codebook(self.get_rotation.detach()[:, 0:1], num_clusters=num_clusters)
        codebook_dict["rotation_im"] = generate_codebook(self.get_rotation.detach()[:, 1:], num_clusters=num_clusters)
        codebook_dict["normal"] = generate_codebook(self.get_normal.detach(), num_clusters=num_clusters)
        codebook_dict["offset_color"] = generate_codebook(self.get_offset_color.detach(), self.inverse_offset_color_activation, num_clusters=num_clusters)
        codebook_dict["diffuse_factor"] = generate_codebook(self.get_diffuse_factor.detach(), num_clusters=num_clusters)
        codebook_dict["shininess"] = generate_codebook(self.get_shininess.detach(), num_clusters=num_clusters)
        codebook_dict["ambient_factor"] = generate_codebook(self.get_ambient_factor.detach(), num_clusters=num_clusters)
        codebook_dict["specular_factor"] = generate_codebook(self.get_specular_factor.detach(), num_clusters=num_clusters)
        if store_dict_path is not None:
            torch.save(codebook_dict, os.path.join(store_dict_path, 'codebook.pt'))
        self._codebook_dict = codebook_dict

    def apply_clustering(self, codebook_dict=None):
        if codebook_dict is None:
            return
        with torch.no_grad():
            self._opacity = codebook_dict["opacity"].evaluate().requires_grad_(True)
            self._scaling = codebook_dict["scaling"].evaluate().view(-1, 3).requires_grad_(True)
            self._rotation = torch.cat((codebook_dict["rotation_re"].evaluate(),
                                codebook_dict["rotation_im"].evaluate().view(-1, 3)), dim=1).squeeze().requires_grad_(True)
            self._normal = codebook_dict["normal"].evaluate().view(-1, 3).requires_grad_(True)
            self._offset_color = codebook_dict["offset_color"].evaluate().view(-1, 3).requires_grad_(True)
            self._diffuse_factor = codebook_dict["diffuse_factor"].evaluate().requires_grad_(True)
            self._shininess = codebook_dict["shininess"].evaluate().requires_grad_(True)
            self._ambient_factor = codebook_dict["ambient_factor"].evaluate().requires_grad_(True)
            self._specular_factor = codebook_dict["specular_factor"].evaluate().requires_grad_(True)

    def freeze_attributes(self):
        self._opacity.requires_grad_(False)
        self._scaling.requires_grad_(False)
        self._rotation.requires_grad_(False)
        self._normal.requires_grad_(False)
        self._offset_color.requires_grad_(False)
        self._diffuse_factor.requires_grad_(False)
        self._shininess.requires_grad_(False)
        self._ambient_factor.requires_grad_(False)
        self._specular_factor.requires_grad_(False)
