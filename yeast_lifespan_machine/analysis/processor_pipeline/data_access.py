import os
import re
import sys

import threading
import time
import warnings
import traceback
import numpy as np
from yeast_lifespan_machine.utils import tifffile
from tqdm import tqdm

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config

defaults = config.CONFIG


def complete_template(template_text, ignore_unused_variables=False, **kwargs):
    expected_vars = set(
        [
            m.split(":")[0].replace("{", "").replace("}", "")
            for m in re.findall(r"{(?!{)[^}]+}(?!})", template_text)
        ]
    )
    assert expected_vars, (
        "No variables matching `{{var_name}}` found in " + f"'{template_text}'!"
    )
    missing_vars = set(expected_vars) - set(kwargs)
    if missing_vars:
        raise ValueError(f"Missing required inputs for template: {missing_vars}")
    if not ignore_unused_variables:
        extra_vars = set(kwargs) - set(expected_vars)
        if extra_vars:
            raise ValueError(f"Inputs {extra_vars} not in '{template_text}'")
    return template_text.format(**kwargs)


def get_imaged_timepoints(experiment_name, position_number, how="all"):
    """
    Get timepoints that have been imaged for a given experiment and position.

    Parameters:
    experiment_name (str): Name of the experiment.
    position_number (int): Position number.
    how (str): How to combine channels. 'all' means all channels must have been images,
        'any' means any channel can have been imaged.
    """
    a = ylm.db.models.ExperimentConfig.objects.get(
        name=experiment_name
    ).get_img_to_bool()[position_number, :, :, :]
    a = a.max(axis=0)  # project along z axis
    if how == "all":
        a = a.min(axis=0)  # take min along c axis
    elif how == "any":
        a = a.max(axis=0)  # take max along c axis
    else:
        raise NotImplementedError(f"how={how} has not been implemented")
    # Return timepoints that are True
    return np.where(a)[0].tolist()


class ImagePaths:
    """Class to help find raw image files.

    Can be indexed into like a numpy array.

    The index of this array are in PTZC order (position, timepoint, z-slice,
    channel)
    """

    DTYPE = "uint16"
    IMAGE_SHAPE = (2048, 2048)
    IMAGE_SIZE = np.prod(IMAGE_SHAPE) * 2  # y, x, bytes/pixel of each raw image
    POSITIONS_PER_CHANNEL = 9

    def __init__(
        self,
        experiment_name,
        root_dir=None,
        rotation=None,
        experiment_config=None,
        experiment_shape=None,
        channel_names=None,
        img_to_bool=None,
    ):
        self.experiment_name = experiment_name
        self.root_dir = root_dir
        if self.root_dir is None:
            self.root_dir = defaults.get("RAW_IMAGES_DIR")
        self._experiment_config = experiment_config

        self._rotation = rotation
        self._channel_names = channel_names
        self._experiment_config = experiment_config
        self._img_to_bool = img_to_bool
        self._exp_shape = experiment_shape
        if self._exp_shape is not None:
            assert len(experiment_shape) == 4, "Experiment shape must be 4D"
            assert all([isinstance(i, int) for i in experiment_shape])

    @property
    def exp_shape(self):
        if self._exp_shape is None:
            self._exp_shape = (
                self.experiment_config.num_positions,
                self.experiment_config.num_z_planes,
                self.experiment_config.num_channels,
                self.experiment_config.num_timepoints,
            )
            if not all(self._exp_shape):
                self._exp_shape = self.experiment_config.get_img_to_bool().shape
        return self._exp_shape

    @property
    def channel_names(self):
        if self._channel_names is None:
            self._channel_names = self.experiment_config.get_img_names()
        return self._channel_names

    @property
    def img_to_bool(self):
        if self._img_to_bool is None:
            self._img_to_bool = self.experiment_config.get_img_to_bool()
        return self._img_to_bool

    @property
    def experiment_config(self):
        if self._experiment_config is None:
            self._experiment_config = ylm.db.models.ExperimentConfig.objects.get(
                name=self.experiment_name
            )
        return self._experiment_config

    @property
    def rotation(self):
        if self._rotation is None:
            self._rotation = self.experiment_config.scope.camera_rotation
        return self._rotation

    @property
    def metadata(self):
        if not hasattr(self, '_metadata'):
            self._metadata = {
                "camera_rotation": self.experiment_config.scope.camera_rotation,
                "pixel_size": self.experiment_config.scope.pixel_size,
                "acquired_on": self.experiment_config.scope.name,
            }
        return self._metadata

    def get_img_absolute_path(self, pos_idx, t_idx, z_idx, c_idx):
        """Get the absolute path to the image."""
        try:
            return os.path.join(
                self.root_dir,
                self.get_img_relative_path(pos_idx, t_idx, z_idx, c_idx, raise_if_not_acquired=True),
            )
        except ValueError:
            return None

    def get_img_relative_path(
        self, pos_idx, t_idx, z_idx, c_idx, raise_if_not_acquired=False
    ):
        """Get the absolute path to the image.

        Raises ValueError if this image was not supposed to be taken.
        """
        self.check_index(pos_idx, t_idx, z_idx, c_idx)
        c_name = self.channel_names[c_idx][1]
        if raise_if_not_acquired:
            acquired = self.img_to_bool[pos_idx, z_idx, c_idx, t_idx]
        else:
            acquired = True
        img_name = self.get_img_name(
            position=pos_idx,
            channel=1 + pos_idx // ImagePaths.POSITIONS_PER_CHANNEL,
            channel_position=pos_idx % ImagePaths.POSITIONS_PER_CHANNEL,
            channel_name=c_name,
            t=t_idx,
            z=z_idx,
        )
        if not acquired:
            raise ValueError(
                f"{img_name} was not to be acquired for {self.experiment_name}"
            )
        return os.path.join(self.experiment_name, "data", f"Pos{pos_idx:02d}", img_name)

    def get_img_name(self, **kwargs):
        """Get the file name (not full path) for a an image.

        Note: This method can be overwritten if images have a naming style.
        """
        template = (
            "Pos{position:02d}_Channel-{channel:02d}"
            "_Position-{channel_position:d}_c{channel_name}"
            "_t{t:03d}_z{z:d}.tif"
        )
        return complete_template(template, **kwargs)

    def check_index(self, pos_idx, t_idx, z_idx, c_idx, limit_t=np.inf):
        if any(
            (
                pos_idx >= self.exp_shape[0],
                z_idx >= self.exp_shape[1],
                c_idx >= self.exp_shape[2],
                t_idx >= min(self.exp_shape[3], limit_t),
            )
        ):
            self.raise_index_error(pos_idx, t_idx, z_idx, c_idx)

    def raise_index_error(self, pos_idx, t_idx, z_idx, c_idx):
        raise IndexError(
            "Index is out of range for this experiment.\n"
            "Requested:\n"
            f" -pox_idx: {pos_idx}\n"
            f" -t_idx:   {t_idx}\n"
            f" -z_idx:   {z_idx}\n"
            f" -c_idx:   {c_idx}\n"
            f"Available:\n"
            f" -pox_idx: {self.exp_shape[0]}\n"
            f" -t_idx:   {self.exp_shape[3]}\n"
            f" -z_idx:   {self.exp_shape[1]}\n"
            f" -c_idx:   {self.exp_shape[2]}\n"
        )

    def __getitem__(self, *args):
        p, z, c, t = self.exp_shape
        image_paths = np.zeros((p, t, z, c), dtype=object)
        # Change all requested values to True
        image_paths[args[0]] = True
        # Fill all places where True with the image path
        idxs = np.transpose(np.where(image_paths == True))
        for idx in idxs:
            image_paths[tuple(idx)] = self.get_img_absolute_path(*idx)
        return image_paths[args[0]]

    @property
    def shape(self):
        p, z, c, t = self.exp_shape
        return (p, t, z, c)

    def get_paths(self, p_idx, t_idx, z_idx, c_idx):
        """Get a path or array of paths"""
        return self[p_idx, t_idx, z_idx, c_idx]


class ImageLoader:
    """Class to load one or more images.

    Images can be accessed with numpy style notation by indexing into this
    object. The dimensions are in PTZCYX order. The number of threads used
    to simultaneously load images can be controlled by the `num_threads`
    kwargs/attribute. More threads is generally faster, but could increase
    the memory overhead.

    ```
    img_stack = loader[:10, :10:2, 0, 0,]

    ```

    Images can be also be loaded with the `load_image` method without any
    concern for multi-threading.

    Images can be preloaded for quick access later:

    ```
    loader.preload_img(0, 0, 0, 0)
    # do some other stuff that takes some time.
    loader.get_img(0, 0, 0, 0) # should already be ready/loaded from disk
    # images can be unloaded to free memory in two ways:
    loader.loaded_images[0, 0, 0, 0] = None
    # or
    loader.unload_all_images()
    ```

    Following this recipe there is no enforced limit on the number of
    threads working to simultaneously load images.


    Kwargs:
        auto_unload_images [bool, default: True] -- Wether to imediately
            unload full fize images immediately after cropping down to the
            requested indexes. Setting this to False is useful if you need
            to access these images again.

        missing_images ['raise', 'warn', 'ignore'] -- How to handle
            missing images. 'raise' will raise a FileNotFound error if
            images were expected to be taken, but can't be found. 'warn'
            will use warning.warn to create a warning message, but missing
            images will be filled with zeros. 'ignore' will silenty fill
            missing images with zeros.

        verbose [bool, default: True] -- Whether or not to display progress
            bars while loading the images.

        cloud_access [boo, default: False] -- Whether or not to allow the
            loader to look in the cloud backups for any images that it
            cannot find locally.

        num_threads [int, default: 4] -- number of threads to use while
            loading images.

    """

    def __init__(
        self,
        experiment_name,
        raw_dir=None,
        backup_dir=None,
        limit_t=np.inf,
        verbose=False,
        missing_images="raise",
        num_threads=4,
        cloud_access=False,
        auto_unload_images=True,
        experiment_shape=None,
        channel_names=None,
        img_to_bool=None,
        bucket=None,
    ):
        if raw_dir is None:
            raw_dir = defaults.get("RAW_IMAGES_DIR")
        self.local_paths = ImagePaths(
            experiment_name,
            raw_dir,
            experiment_shape=experiment_shape,
            channel_names=channel_names,
            img_to_bool=img_to_bool,
        )
        self.raw_images = self.local_paths
        self._img_to_bool = None
        if backup_dir is None:
            backup_dir = defaults.get("TMP_IMAGES_DIR")
        self.backup_paths = ImagePaths(
            experiment_name,
            backup_dir,
            experiment_shape=experiment_shape,
            channel_names=channel_names,
            img_to_bool=img_to_bool,
        )
        self.cloud_access = cloud_access
        # cloud_paths are useful for just get relative paths
        self.cloud_paths = ImagePaths(
            experiment_name,
            "",
            experiment_shape=experiment_shape,
            channel_names=channel_names,
            img_to_bool=img_to_bool,
        )
        self.limit_t = limit_t
        self.loaded_images = self._create_loaded_img_array()
        self.loading_threads = self._create_loading_thread_array()
        self.bucket = bucket
        self.verbose = verbose
        self.shape = self.loaded_images.shape + self.local_paths.IMAGE_SHAPE
        self._rotation = None
        self.num_threads = num_threads
        self.auto_unload_images = auto_unload_images
        assert missing_images in ["raise", "warn", "ignore"]
        self.missing_images = missing_images

    @property
    def rotation(self):
        if self._rotation is None:
            self._rotation = self.local_paths.rotation
        return self._rotation

    @property
    def img_to_bool(self):
        if self._img_to_bool is None:
            self._img_to_bool = self.local_paths.img_to_bool
        return self._img_to_bool

    def _create_loaded_img_array(self):
        """Creates an array to hold the loaded images"""
        num_p, num_z, num_c, num_t = self.local_paths.exp_shape
        self.loaded_images = np.empty(
            (num_p, min(num_t, self.limit_t), num_z, num_c), dtype="object"
        )
        return self.loaded_images

    def _create_loading_thread_array(self):
        """Creates an array to hold the threads that are loading images"""
        num_p, num_z, num_c, num_t = self.local_paths.exp_shape
        self.loading_threads = np.empty(
            (num_p, min(num_t, self.limit_t), num_z, num_c), dtype="object"
        )
        return self.loading_threads

    def load_image(self, pos_idx, t_idx, z_idx, c_idx, paths=None):
        """Load an image.

        No multithreading or cacheing magic. Just load an image given its
        its index.
        """
        if paths is None:
            paths = self.local_paths
        try:
            p = paths.get_img_absolute_path(pos_idx, t_idx, z_idx, c_idx)
        except ValueError as e:
            if self.missing_images == "raise":
                raise e
            elif self.missing_images == "warn":
                warnings.warn(f"{e.args[0]}")
            return np.zeros(ImagePaths.IMAGE_SHAPE, ImagePaths.DTYPE)
        if p is None:
            # This image was never intended to be taken.
            # Just return a blank image. TODO: Should we raise? warn?
            return np.zeros(ImagePaths.IMAGE_SHAPE, ImagePaths.DTYPE)
        try:
            return tifffile.imread(p).squeeze()[
                : ImagePaths.IMAGE_SHAPE[0],  # TODO? Be better about handling
                : ImagePaths.IMAGE_SHAPE[1],  # images with unexpected dims?
            ]
        except FileNotFoundError as e:
            if self.missing_images == "raise":
                raise e
            elif self.missing_images == "warn":
                warnings.warn(f"Missing image: {p}")
            return np.zeros(ImagePaths.IMAGE_SHAPE, ImagePaths.DTYPE)

    def restore_image(self, pos_idx, t_idx, z_idx, c_idx, bucket=None):
        """Copy image back from cloud backups"""
        from . import cloud_data_access as ylm_gcs
        b, obj = bucket, None
        if b is None or obj is None:
            obj = self.cloud_paths[pos_idx, t_idx, z_idx, c_idx]
            if bucket is None:
                b = ylm_gcs.check_ylm_buckets(obj)

        tmp_path = self.backup_paths[pos_idx, t_idx, z_idx, c_idx]
        ylm_gcs.download_from_ylm_bucket(obj, b, tmp_path)
        start_time = time.time()
        while not os.path.exists(tmp_path):
            time.sleep(0.1)
            if time.time() - start_time > 1:
                raise TimeoutError(f"Timed out waiting for {tmp_path} to appear.")
        return tifffile.imread(tmp_path).squeeze()[
            : ImagePaths.IMAGE_SHAPE[0],  # TODO? Be better about handling
            : ImagePaths.IMAGE_SHAPE[1],  # images with unexpected dims?
        ]

    def unload_all_images(self):
        """Unload all images from memory.

        If you just want to unload a single image. Set the value of the index
        in the loaded_images attribute to `None`,
        """
        for th in self.loading_threads.ravel():
            if th is None:
                continue
            th.join()
        self.loading_threads.fill(None)
        self.loaded_images.fill(None)

    def get_num_loaded_images(self):
        """Get the total # of images loaded into memory"""
        return sum([0 if b is None else 1 for b in self.loaded_images.ravel()])

    def get_num_working_threads(self):
        """Get the total # of images that are currently being loaded"""
        return sum([0 if b is None else 1 for b in self.loading_threads.ravel()])

    def _load_img(self, pos_idx, t_idx, z_idx, c_idx, *args, loader=None, **kwargs):
        """Load an image given the pos_idx, t_idx, z_idx, and c_idx."""
        if loader is None:
            loader = self.load_image
        self.loaded_images[pos_idx, t_idx, z_idx, c_idx] = loader(
            pos_idx, t_idx, z_idx, c_idx, *args, **kwargs
        )

    def _missing_img(self, pos_idx, t_idx, z_idx, c_idx):
        """We know this image is missing, just file the expected image with
        zeros.
        """
        self.loaded_images[pos_idx, t_idx, z_idx, c_idx] = np.zeros(
            (self.local_paths.IMAGE_SHAPE)
        )

    def preload_img(self, pos_idx, t_idx, z_idx, c_idx, how="local"):
        """Preload an an image.

        `how` kwargs determines where this image is loaded from. This is
        ignored if the image is already loaded in memory.

        Accepts:
            'not_imaged': fills with zeros
            'local': from 'root_dir' attribute
            'backup': from 'backup_dir' attribute
            'cloud': load from the cloud
        """
        self.local_paths.check_index(pos_idx, t_idx, z_idx, c_idx, limit_t=self.limit_t)
        if self.loaded_images[pos_idx, t_idx, z_idx, c_idx] is not None:
            # dummy thread because image is already loaded
            th = threading.Thread(target=lambda: None)
        elif self.loading_threads[pos_idx, t_idx, z_idx, c_idx] is not None:
            # There is already a loading thread
            return
        elif how == "not_imaged":
            th = threading.Thread(
                target=self._missing_img,
                args=(pos_idx, t_idx, z_idx, c_idx),
            )
        elif how == "local":
            th = threading.Thread(
                target=self._load_img,
                args=(pos_idx, t_idx, z_idx, c_idx),
                kwargs={"paths": self.local_paths},
            )
        elif how == "backup":
            th = threading.Thread(
                target=self._load_img,
                args=(pos_idx, t_idx, z_idx, c_idx),
                kwargs={"paths": self.backup_paths},
            )
        elif how == "cloud":
            assert self.cloud_access, "Don't have cloud access configured!"
            th = threading.Thread(
                target=self._load_img,
                args=(pos_idx, t_idx, z_idx, c_idx),
                kwargs={"loader": self.restore_image, "bucket": self.bucket},
            )
        elif how == "loaded":
            raise AssertionError("Image should have been loaded already...")
        try:
            self.loading_threads[pos_idx, t_idx, z_idx, c_idx] = th
        except IndexError:
            self.local_paths._raise_index_error(pos_idx, t_idx, z_idx, c_idx)
        self.loading_threads[pos_idx, t_idx, z_idx, c_idx].start()

    def preload_timepoint(self, pos_idx, t_idx):
        """Preload all the z and c images for a particular pos/t"""
        for z_idx in range(self.loaded_images.shape[2]):
            for c_idx in range(self.loaded_images.shape[3]):
                self.preload_img(pos_idx, t_idx, z_idx, c_idx)

    def get_timepoint(self, pos_idx, t_idx):
        """Get ZCYX stack of a position/timepoint.
        Blocks untils all images are loaded.
        """
        num_z, num_c = self.loaded_images.shape[2:4]
        zc_stack = np.zeros(
            (num_z, num_c, *self.local_paths.IMAGE_SHAPE),
            dtype="float32",
        )
        self.preload_timepoint(pos_idx, t_idx)
        for z_idx in range(num_z):
            for c_idx in range(num_c):
                zc_stack[z_idx, c_idx, :, :] = self.get_img(
                    pos_idx, t_idx, z_idx, c_idx
                )
        return zc_stack

    def preload_z_stack(self, pos_idx, t_idx, c_idx):
        """Preloads an entire z stack of images"""
        num_z = self.loaded_images.shape[2]
        for z_idx in range(num_z):
            self.preload_img(pos_idx, t_idx, z_idx, c_idx)

    def get_z_stack(self, pos_idx, t_idx, c_idx):
        """Get ZYX satck pof a postion/timepoint/channel.
        Blocks until all images are loaded
        """
        self.preload_z_stack(pos_idx, t_idx, c_idx)
        num_z = self.loaded_images.shape[2]
        z_stack = np.zeros(
            (num_z, *self.local_paths.IMAGE_SHAPE),
            dtype="float32",
        )
        for z_idx in range(num_z):
            z_stack[z_idx, :, :] = self.get_img(pos_idx, t_idx, z_idx, c_idx)
        return z_stack

    def get_img(self, pos_idx, t_idx, z_idx, c_idx, timeout=None):
        """Returns an image. Will block until image has been loaded."""
        self.local_paths.check_index(pos_idx, t_idx, z_idx, c_idx, limit_t=self.limit_t)
        if self.loading_threads[pos_idx, t_idx, z_idx, c_idx] is not None:
            # Image had already been requested
            if self.loading_threads[pos_idx, t_idx, z_idx, c_idx].is_alive():
                # Image is still being loaded, block until Timeout
                self.loading_threads[pos_idx, t_idx, z_idx, c_idx].join(timeout)
                if self.loading_threads[pos_idx, t_idx, z_idx, c_idx].is_alive():
                    raise TimeoutError(
                        "Timed out loading: img @ "
                        f"{self.local_paths.experiment_name}"
                        f"-p{pos_idx}t{t_idx}z{z_idx}c{c_idx}"
                    )
                return self.get_img(pos_idx, t_idx, z_idx, c_idx, timeout)
            else:
                # Image is done being loaded
                self.loading_threads[pos_idx, t_idx, z_idx, c_idx] = None
                return self.loaded_images[pos_idx, t_idx, z_idx, c_idx]
        elif self.loaded_images[pos_idx, t_idx, z_idx, c_idx] is not None:
            # Image has been preloaded before
            res = self.loaded_images[pos_idx, t_idx, z_idx, c_idx]
            if isinstance(res, Exception):
                raise res
            else:
                return res
        else:
            self.preload_img(pos_idx, t_idx, z_idx, c_idx)
            return self.get_img(pos_idx, t_idx, z_idx, c_idx, timeout)

    def get_first_available(self, timeout=None):
        """Get the next available image.

        args: `timeout` -- if None[default] will block until the a image has
            been loaded. timeout is not exact, but the _minimum_ amount of time,
            in seconds, that this will block for.

        returns: tuple: (index[p, t, z, c], image_array)
        """
        assert self.get_num_working_threads() > 0, "No images are being loaded!"
        t0 = time.perf_counter()
        if timeout is None:
            timeout = np.inf
        while True:
            for i, th in enumerate(self.loading_threads.ravel()):
                if isinstance(th, threading.Thread):
                    if not th.is_alive():
                        idxs = np.unravel_index(i, self.loading_threads.shape)
                        return (idxs, self.get_img(*idxs))
            if (time.perf_counter() - t0) > timeout:
                raise TimeoutError("No images were ready within timeout.")

    def estimate(self, p_idx, t_idx, z_idx, c_idx):
        """Estimate the cost of a image request.

        Returns a Estimate object that lists where all the files will
        be loaded from.
        """
        locs = self._find_locations(p_idx, t_idx, z_idx, c_idx)
        self.last_estimate = Estimate(locs, (p_idx, t_idx, z_idx, c_idx))
        return self.last_estimate

    def _find_locations(self, p_idx, t_idx, z_idx, c_idx):
        local = self.local_paths
        backup = self.backup_paths
        if self.cloud_access:
            cloud = self.cloud_paths

        locs = np.empty(self.local_paths.shape, dtype=object)
        locs[p_idx, t_idx, z_idx, c_idx] = -1  # Images to find

        ## TODO(?) Do we really need to check every file? If this takes a long
        ## time, a possible optimization could be to only look for *a* file
        ## and assume the rest are in the same place...

        # Already loaded in memory == 99
        idxs = np.transpose(np.where(locs == -1)).tolist()
        if self.verbose:
            idxs = tqdm(idxs, desc=f"Locating files in memory")
        for idx in idxs:
            if self.loaded_images[tuple(idx)] is not None:
                locs[tuple(idx)] = 4
        # Local paths = 1
        idxs = np.transpose(np.where(locs == -1)).tolist()
        if len(idxs) == 0:
            return locs
        if self.verbose:
            idxs = tqdm(idxs, desc=f"Locating files @ {local.root_dir}")
        for idx in idxs:
            p = local[tuple(idx)]
            if p is not None:  # Image was acquired
                locs[tuple(idx)] = 1 if os.path.exists(p) else -1
            else:
                locs[tuple(idx)] = 0  # Was not images
        # TMP paths = 2
        idxs = np.transpose(np.where(locs == -1)).tolist()
        if len(idxs) == 0:
            return locs
        if self.verbose:
            idxs = tqdm(idxs, desc=f"Locating files @ {backup.root_dir}")
        for idx in idxs:
            locs[tuple(idx)] = 2 if os.path.exists(backup[tuple(idx)]) else -1
        idxs = np.transpose(np.where(locs == -1)).tolist()
        if len(idxs) == 0:
            return locs
        if self.cloud_access:
            from . import cloud_data_access as ylm_gcs
            # Cloud paths = 3
            try:
                ## This just check the first file and assumes the rest are in
                ## the same bucket.
                b, obj = self.bucket, None
                if obj is None:
                    obj = cloud[tuple(idxs[0])]
                if b is None:
                    b = ylm_gcs.check_ylm_buckets(obj)
                ylm_gcs.check_bucket_for_file(obj, b) 
            except FileNotFoundError:
                # the first file is not in any bucket, so lets give up
                for idx in idxs:
                    locs[tuple(idx)] = -1
            else:
                if self.verbose:
                    idxs = tqdm(idxs, desc=f"Locating in cloud")
                for idx in idxs:
                    locs[tuple(idx)] = (
                        3 if ylm_gcs.check_bucket_for_file(obj, b) else -1
                    )
        return locs

    def load_images(
        self, p_idx=None, t_idx=None, z_idx=None, c_idx=None, y_idx=None, x_idx=None
    ):
        """Load images."""
        if p_idx is None:
            p_idx = slice(None, None, None)
        if t_idx is None:
            t_idx = slice(None, None, None)
        if z_idx is None:
            z_idx = slice(None, None, None)
        if c_idx is None:
            c_idx = slice(None, None, None)
        if y_idx is None:
            y_idx = slice(None, None, None)
        if x_idx is None:
            x_idx = slice(None, None, None)
        return self[p_idx, t_idx, z_idx, c_idx, y_idx, x_idx]

    def __getitem__(self, *args):
        assert ... not in args[0], "Sorry we are not that fancy yet!"
        possible_images = np.zeros(self.shape[:-2], dtype=object)
        # Create a full size yx image to crop down with requested slice
        yx = np.zeros(self.local_paths.IMAGE_SHAPE, dtype=bool)
        extra_singlet = False
        if len(args[0]) <= 4:
            possible_images[args[0]] = True
            try:
                shape = possible_images[args[0]].shape
            except AttributeError:
                shape = (1,)
                extra_singlet = True
        else:
            possible_images[args[0][:4]] = True
            try:
                shape = possible_images[args[0][:4]].shape
            except AttributeError:
                shape = (1,)
                extra_singlet = True
            yx = yx[args[0][4:]]
        # Set all requested images to true
        res = np.zeros(
            (np.prod(shape),) + yx.shape,
            dtype="float32",
        )

        if len(args[0]) < 4:
            estimate = self.estimate(*tuple(args[0]))
        else:
            estimate = self.estimate(*tuple(args[0][:4]))

        if estimate.num_cloud:
            if not hasattr(self, "quota") or estimate.cost > self.quota:
                raise UserWarning(
                    f"Quota is not sufficient to load this request for the "
                    f"cloud!. This request requires {estimate.num_cloud} files"
                    f" from cloud. We expect this to cost about "
                    f" ${estimate.cost:.2f}"
                )

        locs = estimate.img_location
        if (locs == -1).sum() > 0:  # There are missing images...
            msg = (
                f"There are {(locs == -1).sum()} missing images of the "
                f"{(locs != None).sum()} images requested!\n"
                f"Could not find:"
            )
            idxs = np.transpose(np.where(locs == -1)).tolist()
            for idx in idxs:
                msg += f"  {self.cloud_paths[tuple(idx)]}\n"
            if self.missing_images == "raise":
                raise FileNotFoundError(msg)
            elif self.missing_images == "warn":
                warnings.warn(msg, UserWarning)
                locs[locs == -1] = 0  # will fill with zeros
            else:  # 'ignore'
                locs[locs == -1] = 0  # will fill with zeros

        idxs = np.transpose(np.where(possible_images == True)).tolist()
        num_to_load = len(idxs)
        num_loaded = 0

        if self.verbose:
            pb = tqdm(total=num_to_load, desc="Loading Images")
        else:
            pb = None
        while num_to_load > 0:
            # We still have images to load
            if num_loaded < len(idxs) and (
                self.get_num_working_threads() < self.num_threads
            ):
                # We have a free worker, start another loading thread
                self.preload_img(
                    *idxs[num_loaded],
                    how=["not_imaged", "local", "backup", "cloud", "loaded"][
                        locs[tuple(idxs[num_loaded])]
                    ],
                )
                num_loaded += 1
            try:
                idx, img = self.get_first_available(timeout=0)
            except TimeoutError:
                continue  # return to top of the loop
            else:
                i = idxs.index(list(idx))
                if len(args[0]) <= 4:
                    res[i, :, :] = img
                else:
                    res[i, :, :] = img[args[0][4:]]
                if self.auto_unload_images:
                    self.loaded_images[tuple(idx)] = None
                num_to_load -= 1
                if pb is not None:
                    pb.update(1)
        if pb is not None:
            pb.close()
        if extra_singlet:
            return res.reshape(shape + yx.shape).squeeze()
        else:
            return res.reshape(shape + yx.shape)

    def rotate(self, img):
        return np.rot90(img, k=self.rotation // 90, axes=[-2, -1])


class Estimate:
    def __init__(self, img_location_array, idxs):
        self.img_location = img_location_array
        self.idxs = tuple(idxs)

        self.num_images = (self.img_location != None).sum()
        self.num_missing = (self.img_location == -1).sum()
        self.num_not_imaged = (self.img_location == 0).sum()
        self.num_local = (self.img_location == 1).sum()
        self.num_backup = (self.img_location == 2).sum()
        self.num_cloud = (self.img_location == 3).sum()
        self.num_loaded = (self.img_location == 4).sum()

        self.num_gb = self.num_cloud * 8.1 / 1000
        self.cost = self.num_gb * 0.13

        self.num_positions = self._get_num_requested_of_dim(0)
        self.num_timepoints = self._get_num_requested_of_dim(1)
        self.num_z_slices = self._get_num_requested_of_dim(2)
        self.num_channels = self._get_num_requested_of_dim(3)

    def _get_num_requested_of_dim(self, d):
        i = np.arange(self.img_location.shape[d])[self.idxs[d]]
        if isinstance(i, np.int64):
            return 1
        else:
            return len(i)

    def __str__(self):
        return (
            f"Requested a total of {self.num_images} images.\n"
            f"  Postions:   {self.num_positions}\n"
            f"  Timepoints: {self.num_timepoints}\n"
            f"  Z-Slices:   {self.num_z_slices}\n"
            f"  Channels:   {self.num_channels}\n"
            f"{self.num_not_imaged} were not imaged!\n"
            f"Will load images from:\n"
            f"  Memory:           {self.num_loaded}\n"
            f"  Regular Storage:  {self.num_local}\n"
            f"  Restored Storage: {self.num_backup}\n"
            f"  Cloud Storage:    {self.num_cloud}\n"
            f"Estimate that this request will cost:\n"
            f"   ${self.cost:.2f}\n"
            f"   GB: {self.num_gb:.2f}"
        )


if __name__ == "__main__":
    ylm.db.connect()
    imgs = ImageLoader(
        "20240814_ScTrajectoriesSingleAddbacks",
        cloud_access=True,
        backup_dir="/tmp/ylm",
    )
    imgs.quota = 1
    imgs.verbose = True
    imgs[0, 1, :, 1]
