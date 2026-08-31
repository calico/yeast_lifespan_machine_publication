"""Legacy standalone image-processing pipeline (kept for reference).

This module has effectively been **replaced by the code in
``yeast_lifespan_machine/process/``** (``process/run_process_experiment.py`` is
what the pipeline API's ``/process`` endpoint runs). Nothing in the shipping
stack depends on this module — it is only runnable directly via its own CLI
(``python -m yeast_lifespan_machine.analysis.processor_pipeline.processor``).
Prefer ``process/`` for new work.
"""

import argparse
import os
import re
import sys
import threading
import time
import contextlib
import string
import random
import atexit
import queue
import warnings
import datetime
import pprint
import json
import itertools
import traceback
import errno

import numpy as np
from yeast_lifespan_machine.utils import tifffile
from tqdm import tqdm

import yeast_lifespan_machine as ylm
from .data_access import ImageLoader
from .utilities import find_best_focus
from .utilities import match_template_to_image
from .utilities import iterative_catcher_finder

from yeast_lifespan_machine.utils import hyperstack_compression
from yeast_lifespan_machine.utils import stack_registration


def create_random_string(k=16):
    """ Generate a random alphanumeric string of length k"""
    valid_chars = list(string.ascii_letters) + list(string.digits)
    return "".join(random.sample(valid_chars, k))


def remove_if_exists(path):
    if os.path.exists(path):
        os.remove(path)


def remove_tmp_dir(tmp_dir):
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass  ## Likely not empty, someone else is using it...


class CatcherHyperstack:
    TMP_DIR = "/tmp/yeast_lifespan_machine_tmp"

    def __init__(
        self,
        experiment_name,  # Experiment name
        channel_number,  # Channel number
        name,
        pos_idx,
        num_t,
        num_z,
        num_c,
        processor_version=None,  # Processor version
        overwrite=False,
        tif_dir=None,
        jpg_dir=None,
        hyperstack_h=256,
        hyperstack_w=256,
        memmapped=False,  # If the array is stored on disk as a memmapped tif
        dtype="uint16",  # dtype to use when saving the stack
        path=None,
        tmp_dir=None,
        **kwargs,
    ):
        self.experiment_name = experiment_name
        self.channel_number = channel_number
        self.name = name
        self.pos_idx = pos_idx
        self.shape = (num_t, num_z, num_c, hyperstack_h, hyperstack_w)
        self.memmapped = False  # Can be set true later
        self.dtype = dtype
        self.tmp_dir = (
            tmp_dir if tmp_dir is not None else self.get_tmp_directory()
        )
        if not os.path.exists(self.tmp_dir):
            os.makedirs(self.tmp_dir)
            atexit.register(lambda p=self.tmp_dir: remove_tmp_dir(p))
        ## Note, this is just the dtype that is used when saving the images.
        ## arrays are stored at 16bit in memory in memmaps.
        assert np.dtype(self.dtype) in [
            np.uint8,
            np.uint16,
        ], "Only handle 8- and 16-bit imges"
        self.path = path
        if memmapped:
            self.stack = self.memmap_stack()
        else:
            self.stack = self._create_memory_stack()
        self.info = dict(kwargs)
        self.tif_path = self._create_tif_path(tif_dir)
        self.jpg_path = self._create_jpg_path(jpg_dir)
        self.db_id = None
        if processor_version is not None:
            try:
                self.db_id = ylm.db.models.ProcessedCatcher.objects.get(
                    experiment__name=self.experiment_name,
                    name=self.name,
                    processor_version=processor_version,
                ).id
            except ylm.db.models.ProcessedCatcher.DoesNotExist:
                pass
        if not overwrite and self.db_id is not None:
            raise ValueError(
                f"A catcher like this already exists! "
                "Set `overwrite` to True to recreate/update this catcher"
            )
        if not overwrite and os.path.exists(self.tif_path):
            raise FileExistsError(
                f"{self.tif_path} already exists and `overwrite!=True`"
            )
        if not overwrite and os.path.exists(self.jpg_path):
            raise FileExistsError(
                f"{self.jpg_path} already exists and `overwrite!=True`"
            )

    def _create_tif_path(self, tif_dir):
        if tif_dir is None:
            return ""
        return os.path.join(tif_dir, self.name + ".tif")

    def _create_jpg_path(self, jpg_dir):
        if jpg_dir is None:
            return ""
        return os.path.join(jpg_dir, self.name + ".jpg")

    def _create_memory_stack(self):
        """ Create a hyperstack of the correct size in memory"""
        self.stack = np.zeros(self.shape, dtype="uint16")
        return self.stack

    def get_tmp_directory(self):
        """ Get a path """
        job_id = os.getenv("SLURM_JOB_ID")
        array_job_id = os.getenv("SLURM_ARRAY_JOB_ID")
        array_task_id = os.getenv("SLURM_ARRAY_TASK_ID")
        if array_job_id is not None:  # Array job
            unique_id = f"{array_job_id}_{array_task_id}"
            return os.path.join(CatcherHyperstack.TMP_DIR, unique_id)
        elif job_id is not None:  # Normal slurm job
            return os.path.join(CatcherHyperstack.TMP_DIR, job_id)
        else:  # Not a slurm job
            return CatcherHyperstack.TMP_DIR

    def memmap_stack(self):
        if self.memmapped:
            return
        if self.path is None:
            self.path = os.path.join(
                self.tmp_dir, f"{self.name}-{create_random_string()}.tmp",
            )
            atexit.register(lambda p=self.path: remove_if_exists(p))

        _stack = tifffile.memmap(self.path, self.shape, dtype="uint16")
        if hasattr(self, "stack"):
            _stack[:, :, :, :, :] = self.stack
        self.stack = _stack
        self.memmapped = True
        return self.stack

    def read(self):
        """ Will read stack from memmapped tif into memory."""
        self.memmapped = False
        self.stack = tifffile.imread(self.path)
        if self.path.endswith(".tmp"):
            os.remove(self.path)
            self.path = None
        return self.stack

    def create_metadata(self, metadata=None):
        if metadata is None:
            metadata = {}
        metadata.update(
            frames=self.shape[0],
            slices=self.shape[1],
            channels=self.shape[2],
            stack_order="xyczt",
        )
        return metadata

    def save(self, metadata=None, **kwargs):
        """`metadata` will be saved with imagej metadata.

        All other kwargs are passed to tifffile.

        Returns paths that were tif and jpgs were saved to.
        """
        if self.memmapped:
            self.read()
        if metadata is None:
            metadata = {}
        md = self.create_metadata(metadata)  # add stack details
        if np.dtype(self.dtype) == np.dtype(np.uint16):
            tifffile.imsave(
                self.tif_path,
                self.stack,
                # imagej=True, #If true, singlet dims will not be preserved
                metadata=md,
                **kwargs,
            )
        else:
            tifffile.imsave(
                self.tif_path,
                hyperstack_compression.eight_bit_by_channel(
                    self.stack, stack_order=md["stack_order"].upper()
                ),
                # imagej=True, #If true, singlet dims will not be preserved
                metadata=md,
                **kwargs,
            )
        hyperstack_compression.save_hyperstack_as_jpg(
            hyperstack=hyperstack_compression.eight_bit_by_channel(
                self.stack, stack_order=md["stack_order"].upper()
            ),
            jpg_path=self.jpg_path,
            jpg_quality=86,
            order=md["stack_order"].upper(),
        )

    def register_with_database(
        self, processor_version, processor_data=None, version_tag=""
    ):
        """ Register a catcher with the database.
        `processor_version` <db_obj> of version>
        `processor_data` <db_obj> of the data generated during processing.

        If not already entered, a new ProcessedCatcher will be
        created.

        If previously entered object,  the `date_created`
        attribute will be updated with todays date.
        """
        if self.db_id is not None:
            db_obj = ylm.db.models.ProcessedCatcher.objects.get(id=self.db_id)
            db_obj.processed_tif = self.tif_path
            db_obj.processed_jpg = self.jpg_path
            db_obj.date_created = datetime.datetime.today()
        else:
            e = ylm.db.models.ExperimentConfig.objects.get(
                name=self.experiment_name
            )
            c = ylm.db.models.ChannelLayout.objects.get(
                device_layout__experiment=e, channel_number=self.channel_number
            )
            (
                db_obj,
                created,
            ) = ylm.db.models.ProcessedCatcher.objects.get_or_create(
                name=self.name,
                position_number=self.pos_idx,
                processed_tif=self.tif_path,
                processed_jpg=self.jpg_path,
                experiment=e,
                channel=c,
                version=version_tag,
            )
            assert created, "This shouldnt happen?!"
        db_obj.processor_version = processor_version
        if processor_data is not None:
            db_obj.processor_data = processor_data
        db_obj.date_created = datetime.datetime.today()
        db_obj.save()
        self.db_id = db_obj.id


class Processor:
    def __init__(
        self,
        experiment_name,
        pos_idx,
        root_dir="/data/yeast_lifespan_machine/raw",
        limit_t=np.inf,
        verbosity=1,
        missing_images="ignore",
        catcher_patch_size=256,
        max_shift=64,
        cloud_access=False,
    ):
        self.img_loader = ImageLoader(
            experiment_name,
            root_dir,
            limit_t=limit_t,
            verbose=(verbosity > 1),
            missing_images=missing_images,
            cloud_access=cloud_access
        )
        if cloud_access:
            self.img_loader.quota = 5
        self.pos_idx = pos_idx
        self.num_p = self.img_loader.loaded_images.shape[0]
        self.num_t = self.img_loader.loaded_images.shape[1]
        self.num_z = self.img_loader.loaded_images.shape[2]
        self.num_c = self.img_loader.loaded_images.shape[3]
        self.xy_drift = [None for i in range(self.num_t)]
        self.time_waiting_on_images = 0
        self.catcher_locs = []
        self.verbose = verbosity > 0
        self.catcher_patch_size = catcher_patch_size
        self.max_shift = max_shift

    @contextlib.contextmanager
    def track_loading_time(self):
        """ Decorators are ugly, but this allows the syntax for tracking
        loading time much better.
        """
        t0 = time.perf_counter()
        yield
        self.time_waiting_on_images += time.perf_counter() - t0

    def find_reference(self, reference_timepoint=20):
        """ Find the reference (best focus) slice for the
            position @ t: `reference_timepoint`.
        """
        ## Load everything from this timepoint, we'll need it anyway...
        self.ref_c_idx = 0
        self.ref_t_idx = reference_timepoint
        self.img_loader.preload_timepoint(self.pos_idx, reference_timepoint)
        z_stack = np.zeros(
            (self.num_z, *self.img_loader.raw_images.IMAGE_SHAPE),
            dtype="uint16",
        )
        with self.track_loading_time():
            z_stack = self.img_loader.get_z_stack(
                self.pos_idx, self.ref_t_idx, self.ref_c_idx
            )
        self.ref_z_idx = find_best_focus(z_stack[:, 512:-512, 512:-512])
        self.ref_img = z_stack[self.ref_z_idx, :, :].astype("float32")
        return self.ref_img

    def get_catchers_from_database(self):
        raise  # Still to do, but probably worth doing.


    def find_catchers(self, image_to_use, template_to_use="BF", num_iterations=3, **kwargs):
        if isinstance(template_to_use, np.ndarray):
            pass  ## image was pass
        elif isinstance(template_to_use, str):
            if os.path.exists(template_to_use):
                template_to_use = tifffile.imread(template_to_use)
            elif template_to_use == "BF":
                template_to_use = tifffile.imread(
                    os.path.join(
                        os.path.dirname(__file__),
                        "resources/catcher_template1.tif",
                    )
                )
            elif template_to_use == "DIC":
                template_to_use = tifffile.imread(
                    os.path.join(
                        os.path.dirname(__file__),
                        "resources/catcher_template_dic.tif",
                    )
                )
            else:
                raise ValueError(
                    "Unable to load catcher template. `template_to_use` must "
                    'either be "BF", "DIC", a path to a tif, or a 2d-array. '
                    f" Not: `{template_to_use}`"
                )
        template_to_use = np.rot90(
            template_to_use,
            k=(-1 * self.img_loader.raw_images.rotation // 90),
            axes=(-2, -1),
        )
        possible_locs = iterative_catcher_finder(
            image_to_use,
            template_to_use,
            num_iterations,
            **kwargs
        )

        self.catcher_locs = self.remove_illegal_catchers(
            possible_locs, self.img_loader.raw_images.IMAGE_SHAPE
        )
        return self.catcher_locs

    def remove_illegal_catchers(self, catcher_locs, img_shape=(2048, 2048)):
        """ Will remove catchers that are too close to the edge of images to
            be able to crop a patch of the appropriate size.
        """
        if catcher_locs is None:
            catcher_locs = self.catcher_locs
        legal_catcher_locs = []
        for i, (y, x) in enumerate(catcher_locs):
            x, y = round(float(x)), round(float(y))
            h, w = self.catcher_patch_size, self.catcher_patch_size
            conditions = (
                ((y - h // 2) < 0),
                ((y + h // 2) > img_shape[-2]),
                ((x - w // 2) < 0),
                ((x + w // 2) > img_shape[-1]),
            )
            if not any(conditions):
                legal_catcher_locs.append([y, x])
            else:
                warnings.warn(
                    f"Pos{self.pos_idx:02d}_x{x:d}_y{y:d} is an illegal catcher"
                )
        self.catcher_locs = np.asarray(legal_catcher_locs)
        return self.catcher_locs

    def get_absolute_catcher_coords(self, x=0, y=0):
        """ Get the x,y coordinates in image that has been de-rotated.

            This method is probably expensive, but I dont want to screw up the
            logic.
        """
        a = np.zeros(self.img_loader.raw_images.IMAGE_SHAPE, dtype=bool)
        a[y, x] = 1
        a = np.rot90(
            a, -1 * self.img_loader.raw_images.rotation // 90, axes=(-2, -1)
        )
        return np.unravel_index(a.argmax(), a.shape)

    def create_hyperstacks(
        self,
        tif_dir,
        jpg_dir,
        processor_version,
        overwrite=False,
        memmap_hyperstacks=True,
        hyperstack_bit_depth="uint16",
        tmp_dir=None,
    ):
        os.makedirs(tif_dir, exist_ok=True)
        os.makedirs(jpg_dir, exist_ok=True)
        _v = getattr(processor_version, 'id', 0)
        _name = f"{self.img_loader.raw_images.experiment_name}-v{_v}"
        locs = (
            (y, x, *self.get_absolute_catcher_coords(x=x, y=y))
            for y, x in self.catcher_locs
        )
        channel_number = (
            1
            + self.pos_idx // self.img_loader.raw_images.POSITIONS_PER_CHANNEL
        )
        try:
            self.catchers = [
                CatcherHyperstack(
                    experiment_name=self.img_loader.raw_images.experiment_name,
                    channel_number=channel_number,
                    tif_dir=tif_dir,
                    jpg_dir=jpg_dir,
                    name=_name + f"Pos{self.pos_idx}x{x_abs:04d}y{y_abs:04d}",
                    pos_idx=self.pos_idx,
                    num_t=self.num_t,
                    num_z=self.num_z,
                    num_c=self.num_c,
                    processor_version=processor_version,
                    hyperstack_h=self.catcher_patch_size,
                    hyperstack_w=self.catcher_patch_size,
                    memmapped=memmap_hyperstacks,
                    dtype=hyperstack_bit_depth,
                    tmp_dir=tmp_dir,
                    overwrite=overwrite,
                    x=x,
                    y=y,
                    x_abs=x_abs,
                    y_abs=y_abs,
                )
                for y, x, y_abs, x_abs in locs
            ]
        except FileExistsError:
            raise
        except ValueError:
            raise
        except OSError: # We get this error when the disk is full
            sys.exit(errno.E2BIG)

    def calculate_drift_from_reference(self, slice_to_align, max_shift=64):
        crop_pix = 256
        if len(slice_to_align.shape) == 2:
            slice_to_align = np.expand_dims(slice_to_align, 0)

        cropped_slice_to_align = slice_to_align[:, crop_pix:-crop_pix, crop_pix:-crop_pix].astype("float32")
        align_to_this_slice = self.ref_img[crop_pix:-crop_pix, crop_pix:-crop_pix]
        
        patch_size = align_to_this_slice.shape[-1]
        stack_registration_options = {
            'fourier_cutoff_radius': .1,
            'shift_mask': np.fft.fftshift(
                np.pad(
                    np.ones((max_shift*2, max_shift*2)),
                    (patch_size-max_shift*2)//2,
                    mode='constant',
                    constant_values=0,
                ).astype('float32')
            )
        }
        drift = stack_registration.stack_registration(
            cropped_slice_to_align,
            align_to_this_slice=align_to_this_slice,
            register_in_place=False,
            **stack_registration_options,
        )
        return drift.squeeze()

    def apply_drifts_to_stack(self, stack, drift):
        """ Apply `drifts` to a `stack`.

            `stack` is a >3dim ndarray.
            `drift` is  a 2 item list of pixels to shift(e.g. [y_pix, x_pix])

            Returns stack of same shape shifted by `drift` pix.
        """
        apply_registration_shifts_options = {}
        original_shape = stack.shape
        stack = stack.reshape(
            (np.prod(stack.shape[:-2]), stack.shape[-2], stack.shape[-1])
        )
        stack_registration.apply_registration_shifts(
            stack,
            registration_shifts=[drift for i in range(len(stack))],
            **apply_registration_shifts_options,
        )
        stack[stack >= 2 ** 16] = 2 ** 16 - 1
        return stack.reshape(original_shape)

    def process_timeseries(self, nthreads=5):
        threads_to_start = queue.Queue()
        running_threads = queue.Queue()
        for t_idx in range(self.num_t):
            threads_to_start.put(
                threading.Thread(target=self.process_timepoint, args=(t_idx,))
            )
        thread_count = 0
        if self.verbose:
            pb = tqdm(total=self.num_t, desc="Processing Timepoints", ncols=80)
        else:
            pb = None
        while threads_to_start.qsize() > 0:
            while running_threads.qsize() < nthreads:
                try:
                    th = threads_to_start.get(block=False)
                except queue.Empty:
                    continue
                th.start()
                running_threads.put(th)
                thread_count += 1
            th = running_threads.get()
            th.join()
            if pb is not None:
                pb.update(1)
                pb.refresh()
        ## Now all threads are running, wait for the last ones:
        while True:
            try:
                th = running_threads.get(block=False)
            except queue.Empty:
                break
            th.join()
            if pb is not None:
                pb.update(1)
                pb.refresh()
        if pb is not None:
            pb.close()

    def process_timepoint(self, t_idx, dump_images=True):
        drift = self.xy_drift[t_idx]
        zc_stack = np.zeros(
            (self.num_z, self.num_c, *self.img_loader.raw_images.IMAGE_SHAPE),
            dtype="float32",
        )
        with self.track_loading_time():
            zc_stack = self.img_loader.get_timepoint(self.pos_idx, t_idx)
        try:
            if drift is None:
                best_focus_idx = find_best_focus(
                    zc_stack[:, 0, 512:-512, 512:-512]
                )
                drift = self.calculate_drift_from_reference(
                    zc_stack[best_focus_idx, 0, :, :],
                    max_shift=self.max_shift
                )
                self.xy_drift[t_idx] = drift
            zc_stack = self.apply_drifts_to_stack(zc_stack, drift)
            for catcher in self.catchers:
                x, y = catcher.info["x"], catcher.info["y"]
                h, w = catcher.shape[-2:]
                catcher.stack[t_idx, ...] = zc_stack[
                    :, :, y - h // 2 : y + h // 2, x - w // 2 : x + w // 2,
                ]
        except:
            self.xy_drift[t_idx] = (np.inf, np.inf)
            tb = '\n'+traceback.format_exc()+'\n'
            print('\n'+traceback.format_exc()+'\n')
        finally:
            if dump_images:
                self.img_loader.loaded_images[
                    self.pos_idx, t_idx, :, :
                ].fill(None)

    def save_hyperstacks(self, metadata=None, compress_tifs=True):
        if metadata is None:
            metadata = {}
        if self.verbose:
            pb = tqdm(
                total=len(self.catchers), desc="Saving Hyperstacks", ncols=80
            )
        else:
            pb = None
        for catcher in self.catchers:
            metadata.update(self.img_loader.raw_images.metadata.copy())
            metadata.update(drifts=np.asarray(self.xy_drift).tolist())
            save_args = {}
            if compress_tifs:
                save_args.update(compress=1)
            catcher.read()
            catcher.stack = np.rot90(
                catcher.stack,
                k=self.img_loader.raw_images.rotation // 90,
                axes=(-2, -1),
            )
            catcher.save(metadata=metadata, **save_args)
            # Cleanup tasks
            catcher.stack = None  # Dump the stack from memory
            if self.verbose:
                pb.update(1)
                pb.refresh()
        if self.verbose:
            pb.close()

    def register_hyperstacks(
        self, processor_version, processor_data=None, version_tag=""
    ):
        """Register all the catchers with the database.

        Requires `tif_path` and `jpg_path` to be set in each catcher's
        `info` dictionary.

        `processor_version` is added to the `processor_version` field of each
        ProcessedCatcher obj.

        `processor_data`, and instance of the
        `ylm.db.models.CatcherProcessorData` table, is added to the
        `processor_data` field of each catcher.

        """
        if self.verbose:
            print("Will register hyperstacks...")
        for catcher in self.catchers:
            catcher.register_with_database(
                processor_version=processor_version,
                processor_data=processor_data,
                version_tag=version_tag,
            )
        if self.verbose:
            print("   Did register hyperstacks!")

    def run(
        self,
        reference_tidx=20,
        catcher_template="BF",
        catcher_finding_iterations=3,
        hyperstack_bit_depth="uint16",
        memmap_hyperstacks=True,
        nthreads=5,
        hyperstack_tif_dir="./",
        hyperstack_jpg_dir="./",
        hyperstack_tmp_dir=None,
        hyperstack_compress_tifs=True,
        register_hyperstacks=True,
        processor_version=None,
        overwrite=False,
        cloud_access=False,
    ):
        """ Run the processor pipeline.

        Will:
            - Optionally, look of processor_version if None and only one is
                available for the experiment
            + check to see if this experiment/position/version has already been
            run and resutls registered to the database. If it has `overwrite`
            must be True to proceed.
            + find best reference image (best focused slice) at specified
            `reference_tidx`
            + find catcher in reference image using specified `catcher_template`
            + use `catcher_finding_iterations` <int> number of iterations to
                find catcher locations. This improved performance on catchers
                that to not perfectly match template or are variable within the
                field of view. 0 will default to old behavior.
            + Create hyperstacks for each catcher.
                * Will crash if files already exists and `overwrite` is False.
                * Will keep temporary stacks either memmapped
                (`memmap_hyperstacks=True`) in `hyperstack_tmp_dir` or in
                memory (`memmap_hyperstacks=False`).
            + Process the time series (`nthreads` simultaneously working)
                * Each timepoint (all C all Z) is loaded
                * Best focus is chosen from c=0 and registration is calculated
                from reference image.
                * Registration is applied to all images of timepoint.
                * Patches are copied from each image into hyperstacks.
            + Hyperstack tifs and jpgs are then saved to directories specified
            in `hyperstack_tif_dir` and `hyperstack_jpg_dir`.
                * Tifs are saved  with specified `hyperstack_bit_depth` (uint8
                or uint16). JPGs are automatically converted to 8 bit.
                * If `hyperstack_compress_tifs` tifs are saved with compression.
                This is most efficient when there are a lot of black images in
                the hyperstack.
            - if `register_hyperstacks` is True:
                * Processing data is registered with the database
                * ProcessedCatchers are then registered with the database.
        """
        if register_hyperstacks:
            if processor_version is None:
                processor_version = ylm.db.models.CatcherProcessingVersion.objects.get(
                    experiment__name=self.img_loader.raw_images.experiment_name
                )
            self.enter_data(processor_version, overwrite, test=True)
        self.find_reference(reference_tidx)
        self.find_catchers(
            self.ref_img,
            catcher_template,
            num_iterations=catcher_finding_iterations
        )
        tif_dir = os.path.join(
            hyperstack_tif_dir,
            self.img_loader.raw_images.experiment_name,
            "processed_hyperstacks",
        )
        jpg_dir = os.path.join(
            hyperstack_jpg_dir,
            self.img_loader.raw_images.experiment_name,
            "processed_hyperstacks",
        )

        self.create_hyperstacks(
            tif_dir=tif_dir,
            jpg_dir=jpg_dir,
            processor_version=processor_version,
            overwrite=overwrite,
            memmap_hyperstacks=memmap_hyperstacks,
            hyperstack_bit_depth=hyperstack_bit_depth,
            tmp_dir=hyperstack_tmp_dir,
        )
        self.process_timeseries(nthreads=nthreads)
        self.save_hyperstacks(
            metadata=dict(
                version_id=getattr(processor_version, "id", None),
                version_description=getattr(
                    processor_version, "description", None
                ),
            ),
            compress_tifs=hyperstack_compress_tifs,
        )
        if register_hyperstacks:
            processor_data = self.enter_data(
                processor_version, overwrite, test=False
            )
            self.register_hyperstacks(
                processor_version=processor_version,
                processor_data=processor_data,
            )

    def enter_data(self, processor_version, overwrite=False, test=False):
        """ Enters data for the processing of a experiment position into the
            database.

            `processor_version` is instance of
            `ylm.db.models.CatcherProcessingVersion` table.

            `overwrite` is ignores if data is already entered and will update
            with most recent data.

            `test=True` will not try to enter, but just check if any data
            has already been entered for the experiment/position/version.


            Returns: `processing_data`, a instance of the
            `ylm.db.models.CatcherProcessingData` table.

        """
        try:
            processor_data = ylm.db.models.CatcherProcessingData.objects.get(
                version=processor_version, position=self.pos_idx
            )
        except ylm.db.models.CatcherProcessingData.DoesNotExist:
            exists = False
            processor_data = None
        else:
            exists = True
        if exists and not overwrite:
            raise RuntimeError(
                "Data has already been entered for processing "
                "the data this way!"
            )
        if test:
            return
        drifts = (
            np.asarray(getattr(self, "xy_drift", []), dtype=float)
            .round(2)
            .tolist()
        )
        if processor_data is None:
            processor_data = ylm.db.models.CatcherProcessingData(
                version=processor_version, position=self.pos_idx
            )
        data = dict(
            drifts_yx=drifts,
            # make sure its an int
            ref_t_idx=int(getattr(self, "ref_t_idx", -1)),
            ref_z_idx=int(getattr(self, "ref_z_idx", -1)),
        )
        processor_data.data = json.dumps(data)
        processor_data.save()
        return processor_data

    def get_report(self):
        report = "\n"
        report += "#" * 79 + "\n"
        report += f'{" Report ":#^79s}\n'
        report += "#" * 79 + "\n"
        report += f"Processed: \n"
        report += f"  {self.img_loader.raw_images.experiment_name}\n"
        report += f"    Position: {self.pos_idx}\n"
        report += "-" * 79 + "\n"
        report += f'{" Loading stats ":-^79s}\n'
        report += "-" * 79 + "\n"
        report += f"Loading Time: {self.time_waiting_on_images: .1f} secs\n"
        report += "-" * 79 + "\n"
        report += f'{" Catchers ":-^79s}\n'
        report += "-" * 79 + "\n"
        for c in getattr(self, "catchers", []):
            report += f'DBID: {getattr(c, "db_id", None)}-\n'
            report += f"  Name: {c.name}\n"
            report += f"   x_loc: {c.info.get('x', None)}\n"
            report += f"   y_loc: {c.info.get('y', None)}\n"
            report += f"   x_loc_abs: {c.info.get('x_abs', None)}\n"
            report += f"   y_loc_abs: {c.info.get('y_abs', None)}\n"
            report += f"   tif: {c.tif_path}\n"
            report += f"   jpg: {c.jpg_path}\n"
        report += "-" * 79 + "\n"
        report += f'{" Processing Details ":-^79s}\n'
        report += "-" * 79 + "\n"
        formatted_drifts = pprint.pformat(
            np.asarray(getattr(self, "xy_drift", None), dtype=float)
            .round(2)
            .tolist(),
            indent=2,
        )
        report += (
            f'Reference timepoint: {getattr(self, "ref_t_idx", None)}\n'
            f"Calculated Drifts:\n {formatted_drifts}\n"
        )
        return report


parser = argparse.ArgumentParser(description="Process experiment/positions")


def str2bool(v):
    if v.lower() in ("yes", "true", "t", "y", "1"):
        return True
    elif v.lower() in ("no", "false", "f", "n", "0"):
        return False
    else:
        raise argparse.ArgumentTypeError("Boolean value expected.")


parser.add_argument(
    "-experiment_name", type=str, default=None, help="Experiment Name"
)
parser.add_argument(
    "-position",
    type=int,
    default=None,
    help="Index of the position to process.",
)
parser.add_argument(
    "-reference_tidx",
    type=int,
    default=20,
    help=(
        "Index of the timepoint to to use as a reference"
        "(catchers locs and drifts)"
    ),
)
parser.add_argument(
    "-catcher_template",
    type=str,
    default="BF",
    help=(
        'Template to use to find catchers ["BF" | "DIC" | `path_to_template`]'
    ),
)

parser.add_argument(
    "-max_shift",
    type=int,
    default=64,
    help='The max number of pixels (y,x) that each timepoint can be shifted.',
)

parser.add_argument(
    "-hyperstack_bit_depth",
    type=str,
    default="uint16",
    help=('bit depth to save the hyperstacks as ["uint16"|"uint8"]'),
)

parser.add_argument(
    "-memmap_hyperstacks",
    type=str2bool,
    nargs="?",
    const=True,
    default=True,
    help=(
        "If false, keep catcher stacks in memory the entire time. "
        "Set true if memory is an issue"
    ),
)

parser.add_argument(
    "-nthreads",
    type=int,
    default=5,
    help=(
        "Number of threads to use to load images. The larger this number the"
        "larger the memory required. General calculation: "
        " 2*X*Y*NUM_C*NUM_Z*num_threads < memory allotment."
    ),
)

parser.add_argument(
    "-hyperstack_tif_dir",
    type=str,
    default="./data/yeast_lifespan_machine/processed_data",
    help="Directory to save processed tifs to.",
)

parser.add_argument(
    "-hyperstack_jpg_dir",
    type=str,
    default="/data/yeast_lifespan_machine/processed_data",
    help="Directory to save processed jpgs to.",
)

parser.add_argument(
    "-hyperstack_compress_tifs",
    type=str2bool,
    nargs="?",
    const=True,
    default=True,
    help=(
        "Save tifs with zlib compression? "
        "(Generally a good idea if you are going to keep them a while)"
    ),
)

parser.add_argument(
    "-register_hyperstacks",
    type=str2bool,
    nargs="?",
    const=True,
    default=True,
    help="Register your processed stacks with the database?",
)

parser.add_argument(
    "-raw_img_dir",
    type=str,
    default="/data/yeast_lifespan_machine/raw",
    help="Directory where raw images directory is mounted.",
)

parser.add_argument(
    "-limit_t",
    type=int,
    default=None,
    help="Limit stacks to `limit_t` timepoints, defaults to all.",
)

parser.add_argument(
    "-verbosity",
    type=int,
    default=1,
    help="0=Nothing, 1=Progress Bars, 2=Debug",
)
parser.add_argument(
    "-hyperstack_tmp_dir",
    type=str,
    default=None,
    help="Path where to keep tmp memmapped hyperstacks",
)
parser.add_argument(
    "-overwrite",
    type=str2bool,
    nargs="?",
    const=True,
    default=False,
    help="Overwrite tifs/jpgs if they exist? Otherwise crash.",
)
parser.add_argument(
    "-processor_version_index",
    type=int,
    default=-1, # -1 can be passed on CL (as opposed to `None`)
    help=(
        "Database id of the set of arguments that have been registered "
        "with the database. Can be `None` if only 1 version is registered,"
        " or"
    ),
)

parser.add_argument(
    "-catcher_finding_iterations",
    type=int,
    default=3,
    help=(
        "Number of iterations to use for pattern matching / averaging "
        "during catcher finding."
    ),
)

parser.add_argument(
    "-allow_cloud_access",
    type=str2bool,
    nargs="?",
    const=True,
    default=False,
    help=(
        "Allow cloud access of raw images?"
        "Be sure your GOOGLE_APPLICATION_CREDENTIALS env variable will be set!"
    ),
)


def main():
    ylm.db.connect()

    args = parser.parse_args()
    pprint.pprint(args.__dict__)

    assert args.experiment_name is not None
    assert args.position is not None
    if args.limit_t is None:
        args.limit_t = np.inf  ## Will be less than the number of timepoints
    if args.hyperstack_tmp_dir == 'None':
        args.hyperstack_tmp_dir = None

    proc = Processor(
        experiment_name=args.experiment_name,
        pos_idx=args.position,
        root_dir=args.raw_img_dir,
        limit_t=args.limit_t,
        verbosity=args.verbosity,
        cloud_access=args.allow_cloud_access,
        max_shift=args.max_shift
    )

    if args.register_hyperstacks:
        processor_filters = dict(experiment__name=args.experiment_name)
        if args.processor_version_index > 0:
            processor_filters.update(id=args.processor_version_index)
        processor_version = ylm.db.models.CatcherProcessingVersion.objects.get(
            **processor_filters
        )
    else:
        processor_version = None
    proc.run(
        reference_tidx=args.reference_tidx,
        catcher_template=args.catcher_template,
        catcher_finding_iterations=args.catcher_finding_iterations,
        hyperstack_bit_depth=args.hyperstack_bit_depth,
        memmap_hyperstacks=args.memmap_hyperstacks,
        nthreads=args.nthreads,
        hyperstack_tif_dir=args.hyperstack_tif_dir,
        hyperstack_jpg_dir=args.hyperstack_jpg_dir,
        hyperstack_compress_tifs=args.hyperstack_compress_tifs,
        hyperstack_tmp_dir=args.hyperstack_tmp_dir,
        register_hyperstacks=args.register_hyperstacks,
        processor_version=processor_version,
        overwrite=args.overwrite,
    )

    if proc.verbose:
        print(proc.get_report())


if __name__ == "__main__":
    main()
