import os
import json
import numpy as np
from itertools import product
from utils.lidar_utils import lidar_to_pano_with_intensities, cal_beam_inclinations


class GWM_Dataloader:
    def __init__(self, args, train=True, train_frame_times=None, dtype=np.float32):
        self.train = train
        self.root_path = args.source_path
        self.max_depth = args.max_depth
        self.train_frame_times = train_frame_times if train_frame_times is not None else self._discover_frames()
        self.max_frame_num = len(self.train_frame_times)
        if self.max_frame_num == 0:
            raise ValueError("No lidar frames found in GWM dataset.")

        self.frameid_2_timestep = [self._format_frame_id(frame_id) for frame_id in self.train_frame_times]
        self.timestep_2_frameid = {
            timestep: idx for idx, timestep in enumerate(self.frameid_2_timestep)
        }

        self.pcds = []
        self.l2ws = []
        self.aabb_min = np.ones(3, dtype=np.float32) * 1e9
        self.aabb_max = np.ones(3, dtype=np.float32) * -1e9
        self.pcds, self.l2ws = self.load_pcds(self.train_frame_times, dtype=dtype)

        self.beam_inclinations = self._load_beam_inclinations(args)
        requested_h = getattr(args, "lidar_H", None)
        if requested_h is not None and requested_h > 0:
            self.beam_inclinations = self._resize_beam_inclinations(self.beam_inclinations, requested_h)
        self.H_lidar = len(self.beam_inclinations)
        self.W_lidar = getattr(args, "lidar_W", 2048)

        self.instances_info = self._load_instances_info()
        self.obj_id_list = self._load_dynamic_obj_id_list()
        self.obj_frames_id = {}
        self.obj_pcd = {}
        self.obj_o2l = {}
        if self.obj_id_list is not None:
            self._load_dynamic_objects()

        if train:
            self.static_pcd = self.load_static_scene()
        self.range_views, self.masks = self.load_rangeview(self.H_lidar, self.W_lidar)

    def _discover_frames(self):
        lidar_dir = os.path.join(self.root_path, "lidar")
        if not os.path.isdir(lidar_dir):
            return []
        frame_ids = []
        for name in os.listdir(lidar_dir):
            if not name.endswith(".bin"):
                continue
            frame_ids.append(int(os.path.splitext(name)[0]))
        return sorted(frame_ids)

    def _format_frame_id(self, frame_id: int) -> str:
        return f"{int(frame_id):03d}"

    def _load_instances_info(self):
        info_path = os.path.join(self.root_path, "instances", "instances_info.json")
        if not os.path.exists(info_path):
            return None
        with open(info_path, "r") as fp:
            return json.load(fp)

    def _load_dynamic_obj_id_list(self):
        if self.instances_info is None:
            return None
        return [int(key) for key in self.instances_info.keys()]

    def _load_beam_inclinations(self, args):
        path = getattr(args, "beam_inclinations_path", "")
        if path and os.path.exists(path):
            if path.endswith(".npy"):
                inclinations = np.load(path).astype(np.float32)
            else:
                inclinations = np.loadtxt(path).astype(np.float32)
            return np.array(inclinations, dtype=np.float32).tolist()
        return self._estimate_beam_inclinations(self.pcds[0])

    def _estimate_beam_inclinations(self, points):
        if points is None or points.shape[0] == 0:
            return cal_beam_inclinations().astype(np.float32).tolist()
        angles = np.arctan2(points[:, 2], np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2))
        rounded = np.unique(np.round(angles, 4))
        if 8 <= len(rounded) <= 256:
            return np.sort(rounded).astype(np.float32).tolist()
        return cal_beam_inclinations().astype(np.float32).tolist()

    def _resize_beam_inclinations(self, inclinations, target_size):
        if len(inclinations) == target_size:
            return inclinations
        min_angle = float(np.min(inclinations))
        max_angle = float(np.max(inclinations))
        resized = np.linspace(min_angle, max_angle, int(target_size)).astype(np.float32)
        return resized.tolist()

    def _build_box_points(self, size, samples=5):
        length, width, height = size
        xs = np.linspace(-length / 2.0, length / 2.0, samples)
        ys = np.linspace(-width / 2.0, width / 2.0, samples)
        zs = np.linspace(-height / 2.0, height / 2.0, samples)
        points = np.array(list(product(xs, ys, zs)), dtype=np.float32)
        return points

    def load_pcds(self, frame_times, dtype=np.float32):
        pcds = []
        l2ws = []
        for frame_id in frame_times:
            frame_name = self._format_frame_id(frame_id)
            lidar_path = os.path.join(self.root_path, "lidar", f"{frame_name}.bin")
            pose_path = os.path.join(self.root_path, "lidar_pose", f"{frame_name}.txt")
            if not os.path.exists(lidar_path) or not os.path.exists(pose_path):
                continue
            pcd = np.fromfile(lidar_path, dtype=dtype).reshape(-1, 4)
            l2w = np.loadtxt(pose_path).astype(np.float32)

            intensities = pcd[:, 3]
            max_intensity = float(np.max(intensities)) if intensities.size > 0 else 1.0
            if max_intensity > 1.0:
                pcd[:, 3] = intensities / max_intensity

            pcd_world = (np.pad(pcd[:, :3], ((0, 0), (0, 1)), constant_values=1) @ l2w.T)[:, :3]
            self.aabb_min = np.minimum(self.aabb_min, np.min(pcd_world, axis=0))
            self.aabb_max = np.maximum(self.aabb_max, np.max(pcd_world, axis=0))

            pcds.append(pcd)
            l2ws.append(l2w)

        if len(pcds) == 0:
            raise ValueError("No valid lidar/pose pairs found for GWM dataset.")
        return pcds, l2ws

    def load_static_scene(self):
        max_points_total = 500000
        points_per_frame = max(1, max_points_total // max(self.max_frame_num, 1))
        world_points = []
        for pcd, l2w in zip(self.pcds, self.l2ws):
            pcd_world = (np.pad(pcd[:, :3], ((0, 0), (0, 1)), constant_values=1) @ l2w.T)[:, :3]
            if pcd_world.shape[0] > points_per_frame:
                indices = np.random.choice(pcd_world.shape[0], points_per_frame, replace=False)
                pcd_world = pcd_world[indices]
            world_points.append(pcd_world)
        static_pcd = np.concatenate(world_points, axis=0)
        if static_pcd.shape[0] > max_points_total:
            indices = np.random.choice(static_pcd.shape[0], max_points_total, replace=False)
            static_pcd = static_pcd[indices]
        return static_pcd

    def _load_dynamic_objects(self):
        frameid_map = {frame_id: idx for idx, frame_id in enumerate(self.train_frame_times)}
        for key, obj_data in self.instances_info.items():
            obj_id = int(key)
            frames = obj_data["frame_annotations"]["frame_idx"]
            poses = obj_data["frame_annotations"]["obj_to_world"]
            sizes = obj_data["frame_annotations"]["box_size"]
            obj_frames = []
            obj_o2l = {}
            obj_sizes = []
            for frame_idx, pose_flat, size in zip(frames, poses, sizes):
                if frame_idx not in frameid_map:
                    continue
                local_idx = frameid_map[frame_idx]
                obj_to_world = np.array(pose_flat, dtype=np.float32).reshape(4, 4)
                world_to_lidar = np.linalg.inv(self.l2ws[local_idx])
                obj_to_lidar = world_to_lidar @ obj_to_world
                obj_o2l[str(local_idx)] = obj_to_lidar
                obj_frames.append(local_idx)
                obj_sizes.append(size)
            if len(obj_frames) == 0:
                continue
            size_avg = np.mean(np.array(obj_sizes, dtype=np.float32), axis=0)
            self.obj_frames_id[str(obj_id)] = sorted(list(set(obj_frames)))
            self.obj_o2l[str(obj_id)] = obj_o2l
            self.obj_pcd[str(obj_id)] = self._build_box_points(size_avg)
        if len(self.obj_pcd) == 0:
            self.obj_id_list = None
        else:
            self.obj_id_list = [int(key) for key in self.obj_pcd.keys()]

    def load_rangeview(self, H_lidar, W_lidar):
        range_views = []
        masks = []
        for frame_idx in range(self.max_frame_num):
            pano, intensities, mask = lidar_to_pano_with_intensities(
                local_points_with_intensities=self.pcds[frame_idx],
                lidar_H=H_lidar,
                lidar_W=W_lidar,
                beam_inclinations=self.beam_inclinations,
                max_depth=self.max_depth,
            )
            range_view = np.zeros((H_lidar, W_lidar, 3))
            range_view[:, :, 1] = intensities
            range_view[:, :, 2] = pano
            ray_drop = np.where(range_view.reshape(-1, 3)[:, 2] <= 0.0, 0.0, 1.0).reshape(H_lidar, W_lidar, 1)
            image_lidar = np.concatenate(
                [
                    ray_drop,
                    np.clip(range_view[:, :, 1, None], 0, 1),
                    range_view[:, :, 2, None],
                ],
                axis=-1,
            )
            range_views.append(image_lidar)
            masks.append(mask)
        return range_views, masks

    def get_frames_nums(self):
        return self.max_frame_num

    def get_static_pcd(self):
        return self.static_pcd

    def get_obj_pcd(self, object_id):
        return self.obj_pcd[str(object_id)]

    def get_rangeview(self, frame_idx):
        return self.range_views[frame_idx]

    def get_mask(self, frame_idx):
        return self.masks[frame_idx]

    def getlidar2world(self):
        return self.l2ws

    def getlidar2world_newcar(self):
        return self.l2ws

    def get_obj2lidar(self, occurred_frame_idx, object_id, newcar_render=None):
        return self.obj_o2l[str(object_id)][str(occurred_frame_idx)]

    def get_obj_frames(self, object_id):
        return self.obj_frames_id[str(object_id)]

    def get_dynamic_obj_id_list(self):
        return self.obj_id_list

    def get_beam_inclination(self):
        return self.beam_inclinations

    def get_lidar_res(self):
        return self.W_lidar, self.H_lidar
