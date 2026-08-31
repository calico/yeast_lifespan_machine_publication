"""The single hardware owner for the web acquisition app.

Why this exists
---------------
The scope/experiment objects are **not** safe for concurrent access and are
per-process singletons. Every scope operation runs as a ``CustodyThread``
serialized on ``scope.camera``, an ``ObjectInSubprocess`` whose pipe lock
*raises* ``RuntimeError`` (it does not block) if two threads call it at once
(see ``utils/concurrency_tools.py``). The old tkinter GUI avoided this simply by
being one operator issuing one action at a time on the Tk main thread.

``AcquisitionSession`` reproduces that discipline for the webapp:

* It is a process-wide singleton, built once in the FastAPI ``lifespan`` and torn
  down on shutdown. The app must therefore run with a **single uvicorn worker**
  and **no ``--reload``** in production (``mp.set_start_method('spawn')`` makes
  re-forking fragile).
* All hardware access is funnelled through **one owner thread** fed by a queue.
  FastAPI handlers never touch the scope directly — they ``call(fn, ...)`` which
  enqueues ``fn`` and blocks on its result. This is the single serialization
  point that replaces the Tk main thread.

The hardware/experiment build itself (which spawns the camera/display
subprocesses) also runs on the owner thread, so the whole hardware lifecycle
lives on exactly one thread.
"""

from __future__ import annotations

import json
import os
import queue
import time
import threading
import datetime
from concurrent.futures import Future
from typing import Any, Callable, Optional

from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.utils.logging import LifespanLogger

from .frames import FrameSink, WebStreamingDisplay

logger = LifespanLogger()

# Sentinel pushed onto the command queue to stop the owner thread.
_STOP = object()


class SafetyFaultError(RuntimeError):
    """Raised when a resume is attempted while the experiment is safety-faulted.

    The router turns this into a confirmation prompt rather than a hard 500.
    """


class ExploreOverwriteError(RuntimeError):
    """Raised when exploration would overwrite an existing device map.

    The router turns this into a confirmation prompt (force=True to proceed).
    """


def _is_mock() -> bool:
    """Whether the app is running against mocked hardware.

    ``MOCK_YLM_HARDWARE`` must be set *before* the package is imported for the
    driver mocks to take effect (see ``lifespan_machine_scope`` import block), so
    it is the authoritative signal. ``YLM_ACQ_MOCK`` is accepted as an explicit
    alias for readability in compose files.
    """
    return bool(os.getenv("MOCK_YLM_HARDWARE")) or bool(os.getenv("YLM_ACQ_MOCK"))


class AcquisitionSession:
    """Owns the scope + experiment and serializes all access through one thread."""

    def __init__(self) -> None:
        self._q: "queue.Queue[Any]" = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name="ylm-acq-owner", daemon=True
        )
        self.mock = _is_mock()

        # Hardware handles — populated by ``_build`` on the owner thread.
        self.scope = None
        self.experiment = None
        self.db_backed = False

        # Live-view: every acquired frame is teed into this sink by the scope's
        # WebStreamingDisplay; the /live.mjpeg endpoint reads it.
        self.frame_sink = FrameSink()

        # UI/session state the tkinter version kept in widgets. Kept here so it
        # survives browser reconnects (the browser is stateless; the session is
        # the source of truth).
        self.origin_defined = False
        self.device_explored = False
        self.last_image_path: Optional[str] = None
        self._explore_active = False
        # Surfaced to the UI so a crash in the background run/explore threads is
        # visible instead of only landing in the server log.
        self.last_error: Optional[str] = None
        self._run_was_alive = False
        # Cached panel readouts. While a run or explore is active those threads
        # own the scope's (serial) hardware, so panel GETs must NOT read hardware
        # concurrently — that interleaves serial comms and wedges the scope.
        # We serve these caches instead and only refresh them when idle.
        self._cache_stage: Optional[dict] = None
        self._cache_af: Optional[dict] = None
        self._cache_mfc: Optional[dict] = None
        self._built = threading.Event()
        self._build_error: Optional[BaseException] = None

    # ── lifecycle ────────────────────────────────────────────────────
    def start(self) -> None:
        """Start the owner thread and build the hardware (blocking)."""
        self._thread.start()
        # Build on the owner thread so the camera/display subprocesses and every
        # later hardware call all originate from the same thread.
        try:
            self.call(self._build)
        except BaseException as e:  # noqa: BLE001 — surface build failure to caller
            self._build_error = e
            raise
        self._built.set()

    def shutdown(self) -> None:
        """Tear down the experiment and stop the owner thread (blocking)."""
        try:
            if self.experiment is not None:
                # Mirrors MainYlmGui.close(): stop any run, then quit hardware.
                self.call(self._teardown)
        except Exception as e:  # noqa: BLE001 — best-effort teardown
            logger.exception(e)
        finally:
            self._q.put(_STOP)
            self._thread.join(timeout=10)

    # ── command plumbing ─────────────────────────────────────────────
    def submit(self, fn: Callable, *args, **kwargs) -> "Future":
        """Enqueue ``fn`` to run on the owner thread; return a Future."""
        fut: "Future" = Future()
        self._q.put((fn, args, kwargs, fut))
        return fut

    def call(self, fn: Callable, *args, **kwargs):
        """Run ``fn`` on the owner thread and block for its result.

        Async endpoints should invoke this via ``asyncio.to_thread(session.call,
        ...)`` so the event loop is never blocked.
        """
        return self.submit(fn, *args, **kwargs).result()

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is _STOP:
                return
            fn, args, kwargs, fut = item
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn(*args, **kwargs))
                except BaseException as e:  # noqa: BLE001 — propagate to caller
                    fut.set_exception(e)

    # ── build / teardown (run on the owner thread) ───────────────────
    def _build(self) -> None:
        """Construct scope (+ mocked experiment) — mirrors main_acquisition_gui.

        In mock mode a full ``MockedExperimentConfig`` experiment is built so the
        demo is usable immediately. In real mode only the scope is built here;
        the experiment is chosen at runtime via ``select_experiment`` (Phase 2).
        """
        import yeast_lifespan_machine as ylm
        from yeast_lifespan_machine.hardware_control import lifespan_machine_scope as lms
        from yeast_lifespan_machine.hardware_control import microfluidics_controller
        from yeast_lifespan_machine.acquisition import experiment as experiment_mod

        # Configures the Django ORM only (no MySQL connection is opened here);
        # even a mocked scope references ylm.db.models.
        ylm.db.connect()

        # This API's scope uses a dedicated in-process display that streams frames
        # to the web (no napari, no display subprocess). Defined here (not at
        # module top) because `lms` is imported lazily to respect the
        # MOCK_YLM_* import-time env contract. The closure captures our sink.
        sink = self.frame_sink

        class WebAcquisitionScope(lms.LifespanMachineMicroscope):
            def _init_display(self):
                self.display = WebStreamingDisplay(sink)

        ScopeClass = WebAcquisitionScope

        # DB-backed: build the scope from a database Scope row (YLM_ACQ_SCOPE for
        # the demo, else this instrument's COMPUTERNAME). The MOCK_YLM_* env still
        # fakes the drivers, so a DB scope drives mocked hardware in the demo.
        # Falls back to the fully-offline mocked_config when no DB scope is found
        # (local dev without a database) — only in mock mode.
        scope_name = os.getenv("YLM_ACQ_SCOPE") or os.getenv("COMPUTERNAME")
        scope_config = None
        if scope_name:
            try:
                scope_config = lms.get_scope_config_from_database(scope_name)
                logger.print(f"Loaded scope {scope_name!r} from database")
            except Exception as e:  # noqa: BLE001
                if not self.mock:
                    raise
                logger.print(
                    f"No DB scope {scope_name!r} ({e}); using offline mocked_config"
                )

        self.db_backed = scope_config is not None
        if not self.db_backed:
            scope_config = lms.mocked_config
            scope_config.microfluidicscontrollerconfig = (
                microfluidics_controller.DefaultMicroFluidicsConfiguration
            )
            additional = json.loads(scope_config.additional_configuration)
            additional["hw_autofocus"] = {"type": "purefocus850", "which_port": "COM4"}
            scope_config.additional_configuration = json.dumps(additional)

        # For the mocked demo, always write under the repo data/ folder (or
        # YLM_ACQ_STORAGE) — never the DB row's (container-specific) path or a
        # home dir. In-memory only; the DB row is not modified.
        if self.mock:
            scope_config.local_storage_path = config.acq_demo_storage()
            scope_config.network_storage_mount_point = config.acq_demo_net_storage()
            # Never post to a live chat webhook from a mocked/demo instrument.
            # The DEMO_YLM scope row can carry a real webhook_url (cloned by
            # seed_demo_scope / shipped in db.sql.gz); left in place it (a) leaks
            # a secret and (b) wedges the run — broadcast() enqueues an httplib2
            # POST with no timeout that finish_scope_tasks() then joins on the
            # run thread, so an unreachable webhook hangs imaging. Blanking it
            # here (in memory; the DB row is untouched) makes _init_message_poster
            # leave message_poster = None. See also seed_demo_scope.py.
            if getattr(scope_config, "webhook_url", None):
                scope_config.webhook_url = ""

        logger.print(
            f"Building {'mocked ' if self.mock else ''}scope "
            f"({'DB: ' + scope_name if self.db_backed else 'offline mocked_config'})..."
        )
        self.scope = ScopeClass(scope_config)
        # Prefer brightfield; fall back to whatever channel the scope has.
        try:
            self.scope.set_imaging_channel("BF")
        except Exception:  # noqa: BLE001
            channels = list(getattr(self.scope, "channels", {}) or {})
            if channels:
                self.scope.set_imaging_channel(channels[0])

        if self.mock:
            # Warm the mocked camera's device-geometry cache up front, in THIS
            # (parent) process. The first frame render otherwise triggers a
            # one-time DXF bake (needs ezdxf, tens of seconds, memory-heavy) —
            # but in the web app that first render happens inside the camera
            # subprocess during a run, where the bake can OOM-kill the child (a
            # silent zombie) and wedge acquisition. The bake writes a disk cache
            # the subprocess then loads sub-second. The CLI demo does the same in
            # experiment._demo_acquire; the web build must too. Best-effort.
            try:
                from yeast_lifespan_machine.hardware_control.mocked_hardware.mocked_interfaces \
                    import mocked_dxf_scene

                if not mocked_dxf_scene.cache_is_ready():
                    logger.print(
                        "Preparing the mocked camera (baking device geometry "
                        "cache; first run only, this can take a minute or two)..."
                    )
                mocked_dxf_scene.prepare_scene()
                logger.print("Mocked camera ready.")
            except Exception as e:  # noqa: BLE001 — warm-up is best-effort
                logger.warning(
                    f"Could not pre-bake the mocked camera geometry cache: {e}"
                )

        if not self.db_backed:
            # Offline dev: build a mocked experiment so the demo works with no DB.
            self.experiment = experiment_mod.YlmExperiment(
                self.scope, experiment_mod.MockedExperimentConfig()
            )
            self._load_device_map_if_present()
            self._refresh_checklist()
        # DB-backed: no experiment until one is chosen via /experiment/select.
        logger.print("Acquisition session ready.")

    def _teardown(self) -> None:
        exp = self.experiment
        if exp is None:
            return
        try:
            exp.stop_run()
            self._join_run(timeout=20)
        except Exception as e:  # noqa: BLE001
            logger.exception(e)
        try:
            # Only quit once the run thread has exited — quit() closes the
            # network_transfer_process ObjectInSubprocess, which the run thread
            # also uses; overlapping them trips the pipe-lock RuntimeError.
            exp.quit()
        except Exception as e:  # noqa: BLE001
            logger.exception(e)

    def _join_run(self, timeout: Optional[float] = None) -> None:
        """Wait for the experiment run thread to exit after a stop, if any."""
        rt = getattr(self.experiment, "run_thread", None)
        if rt is not None and rt.is_alive():
            try:
                rt.get_result(timeout=timeout)
            except Exception:  # noqa: BLE001 — a stopped run re-raises; ignore here
                pass

    def _load_device_map_if_present(self) -> None:
        """Best-effort load of a saved device map (mirrors GUI startup)."""
        from yeast_lifespan_machine.acquisition import experiment as experiment_mod

        exp = self.experiment
        path = os.path.join(exp.experiment_folder, "device.pkl")
        try:
            exp.device = experiment_mod.positions.loader(path, scope=exp.scope)
        except FileNotFoundError:
            pass
        except Exception as e:  # noqa: BLE001 — corrupt map should not block boot
            logger.exception(e)

    def _refresh_checklist(self) -> None:
        """Recompute checklist flags from the device (mirrors GUI _checklist)."""
        exp = self.experiment
        if exp is None or not hasattr(exp, "device"):
            return
        device = exp.device
        self.origin_defined = getattr(device, "origin", None) is not None
        channels = getattr(device, "channels", []) or []
        self.device_explored = (
            self.origin_defined
            and sum(c is not None for c in channels) == device.num_channels
        )

    # ── control actions (run on the owner thread via ``call``) ───────
    # These mirror the button handlers in main_acquisition_gui.py. They assume
    # they execute on the owner thread, which serializes hardware access.
    def _require_experiment(self):
        if self.experiment is None:
            raise RuntimeError("No experiment is selected")
        return self.experiment

    def _supporting_dir(self) -> str:
        exp = self._require_experiment()
        path = exp.supporting_data_folder
        os.makedirs(path, exist_ok=True)
        return path

    @staticmethod
    def _ts() -> str:
        return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")

    def act_start_live(self) -> None:
        self.scope.start_live()

    def act_stop_live(self) -> None:
        self.scope.stop_live()

    def act_snap(self) -> str:
        path = os.path.join(self._supporting_dir(), f"snapped_image.{self._ts()}.tif")
        self.scope.snap3(file_name=path, blocking=True)
        self.last_image_path = path
        return path

    def act_start_record(self) -> str:
        record_dir = os.path.join(
            self._supporting_dir(),
            datetime.datetime.now().strftime("Recording-%Y%m%d-%H%M%S"),
        )
        os.makedirs(record_dir, exist_ok=True)
        self.scope.start_record(record_dir)
        return record_dir

    def act_stop_record(self) -> None:
        self.scope.stop_record()

    # Live-view contrast is pure display state on the frame sink — no hardware,
    # so these can run off the owner thread.
    def set_contrast(self, auto: bool, vmin=None, vmax=None) -> dict:
        self.frame_sink.set_contrast(auto, vmin, vmax)
        return self.frame_sink.get_contrast()

    def get_contrast(self) -> dict:
        return self.frame_sink.get_contrast()

    def act_focus(self) -> None:
        # Non-blocking hardware/software autofocus (as in the GUI).
        self.scope.autofocus(blocking=False)

    def act_stack(self, num_slices: int, width_microns: float) -> str:
        """Acquire a z-stack — mirrors MainYlmGui.stack()."""
        import numpy as np

        num_slices = int(num_slices)
        width_microns = float(width_microns)
        z_positions = np.linspace(-width_microns / 2, width_microns / 2, num_slices)
        ts = self._ts()
        support = self._supporting_dir()

        self.scope.create_z_stack(z_positions)
        imgs = []
        for z_idx in range(len(z_positions)):
            path = os.path.join(support, f"snapped_stack.{ts}.z{z_idx}.tif")
            th = self.scope.move_to_next_z_slice()
            th.get_result()
            _, img = self.scope.snap3(file_name=path, blocking=True)
            imgs.append(img)
        # Return the stage to its start (the GUI advances once more past the last).
        self.scope.move_to_next_z_slice()
        stack = np.concatenate(imgs, axis=0)
        self.scope.display_buffer(stack)
        self.last_image_path = os.path.join(support, f"snapped_stack.{ts}.z*.tif")
        return self.last_image_path

    # ── experiment selection (owner thread) ──────────────────────────
    def list_experiments(self) -> list[dict]:
        """Available experiments for this instrument (mirrors the Tk picker).

        In fully-mocked mode there is no DB experiment set, so we return just the
        currently-loaded mocked experiment.
        """
        exp = self.experiment
        current = getattr(getattr(exp, "configuration", None), "name", None)
        scope = self.scope
        scope_config = getattr(scope, "configuration", None) or getattr(
            scope, "scope_config", None
        )
        names: list[str] = []
        try:
            if scope_config is not None and hasattr(scope_config, "experimentconfig_set"):
                names = [e.name for e in scope_config.experimentconfig_set.all()][::-1]
        except Exception as e:  # noqa: BLE001 — DB may be unavailable (mock/offline)
            logger.exception(e)
        if current and current not in names:
            names = [current] + names
        return [{"name": n, "active": n == current} for n in names]

    def select_experiment(self, name: str) -> dict:
        """Rebuild the experiment for ``name`` — only allowed when idle."""
        if self._is_running():
            raise RuntimeError("Cannot switch experiments while a run is active")
        import yeast_lifespan_machine as ylm

        exp_config = ylm.db.models.ExperimentConfig.objects.get(name=name)
        self._rebuild_experiment(exp_config)
        return {"name": name}

    def reset_experiment(self) -> dict:
        """Restart the current experiment fresh — zeroes acquisition progress.

        Rebuilds the YlmExperiment (new progress array + new state-file version),
        so a subsequent run starts at T0. The explored device map is preserved;
        re-run Explore Device to rebuild that. Only allowed when idle.
        """
        if self._is_running():
            raise RuntimeError("Pause the run before resetting the experiment")
        from yeast_lifespan_machine.acquisition import experiment as experiment_mod

        old_cfg = self._require_experiment().configuration
        if isinstance(old_cfg, experiment_mod.MockedExperimentConfig):
            new_cfg = experiment_mod.MockedExperimentConfig()
        else:
            import yeast_lifespan_machine as ylm

            new_cfg = ylm.db.models.ExperimentConfig.objects.get(name=old_cfg.name)
        self._rebuild_experiment(new_cfg)
        return {"name": getattr(new_cfg, "name", None)}

    def _rebuild_experiment(self, exp_config) -> None:
        """Build a fresh YlmExperiment on the current scope, keeping device map."""
        from yeast_lifespan_machine.acquisition import experiment as experiment_mod

        old = self.experiment
        if old is not None:
            try:
                old.stop_run()
                self._join_run(timeout=20)
            except Exception:  # noqa: BLE001
                pass
        self.experiment = experiment_mod.YlmExperiment(self.scope, exp_config)
        self._load_device_map_if_present()
        self._refresh_checklist()

    # ── run lifecycle (owner thread) ─────────────────────────────────
    def _is_running(self) -> bool:
        rt = getattr(self.experiment, "run_thread", None)
        return bool(rt is not None and rt.is_alive())

    def act_start_run(self) -> None:
        """Start the timelapse (mirrors MainYlmGui.start_imaging_action)."""
        from django.db import close_old_connections

        exp = self._require_experiment()
        close_old_connections()
        if getattr(self.scope, "live_mode", False):
            self.scope.stop_live()
        if getattr(self.scope, "record_mode", False):
            self.scope.stop_record()
        exp.start_run()

    def act_pause_run(self) -> None:
        exp = self._require_experiment()
        exp.stop_run()
        self._join_run(timeout=20)
        try:
            exp.broadcast("Experiment was stopped/paused")
        except Exception:  # noqa: BLE001 — broadcast is best-effort (chat/db)
            pass

    def is_safety_faulted(self) -> bool:
        exp = self.experiment
        fn = getattr(getattr(exp, "configuration", None), "is_safety_faulted", None)
        if fn is None:
            return False
        try:
            return bool(fn())
        except Exception:  # noqa: BLE001
            return False

    def act_resume_run(self, clear_fault: bool = False) -> None:
        """Resume a paused timelapse (mirrors _resume_imaging_action).

        If the experiment is in a safety-fault state the caller must pass
        ``clear_fault=True`` (the UI confirms first); otherwise a RuntimeError
        flagged as a safety fault is raised for the router to turn into a prompt.
        """
        exp = self._require_experiment()
        if self.is_safety_faulted():
            if not clear_fault:
                raise SafetyFaultError(
                    "Experiment is in a safety fault (pressures dropped to 0). "
                    "Confirm the issue is resolved to clear and resume."
                )
            exp.configuration.clear_safety_fault()
        self.act_start_run()

    # ── recovery: clear scope tasks (runs OFF the owner thread) ──────
    def clear_scope_tasks(self) -> dict:
        """Unwedge the microscope after a crash.

        IMPORTANT: this is invoked directly from a request threadpool, NOT via
        ``call`` — if a hung hardware call has blocked the owner thread, a
        command queued to it would never run. Recovery works purely by (a)
        signalling in-flight tasks to bail via the ``cancel_pending_tasks`` flag
        and (b) releasing custody orphaned by already-crashed tasks — it does not
        call the camera ObjectInSubprocess, so it is safe from another thread.
        Mirrors what MainYlmGui's "Clear Scope Tasks/State" did (stop_run) but
        made robust against a wedged owner thread.
        """
        import queue as _queue

        scope = self.scope
        exp = self.experiment
        freed = 0

        # 1. Stop the run loop and signal all scope tasks to return ASAP.
        if exp is not None:
            exp.running = False
        if scope is not None:
            scope.cancel_pending_tasks = True

        # 2. Cancel an in-progress device exploration (cooperative flag).
        device = getattr(exp, "device", None)
        if device is not None:
            try:
                device._explore = False
            except Exception:  # noqa: BLE001
                pass
        self._explore_active = False

        # 3. Release custody held by crashed tasks, then drain the queue with a
        #    short per-task timeout so a genuinely hung task can't block recovery.
        if scope is not None:
            try:
                scope.unblock_tasks()
            except Exception as e:  # noqa: BLE001
                logger.exception(e)
            # Drain the queue, releasing custody held by crashed/blocked tasks.
            # Time-bounded so a genuinely hung task (e.g. a wedged camera
            # subprocess blocked in pipe.recv) can't make recovery itself hang.
            tq = getattr(scope, "task_queue", None)
            deadline = time.monotonic() + 6.0
            while tq is not None and not tq.empty() and time.monotonic() < deadline:
                try:
                    th = tq.get_nowait()
                except _queue.Empty:
                    break
                try:
                    th.get_result(timeout=0.3)
                except Exception:  # noqa: BLE001 — crashed or still hung
                    custody = getattr(th, "custody", None)
                    if custody is not None:
                        try:
                            custody.release()
                            freed += 1
                        except Exception:  # noqa: BLE001
                            pass
            # 4. Reset flags so new work can proceed.
            scope.cancel_pending_tasks = False
            try:
                scope.live_mode = False
                scope.record_mode = False
            except Exception:  # noqa: BLE001
                pass

        self.last_error = None
        logger.print(f"Cleared scope tasks (released custody on {freed} task(s)).")
        return {"ok": True, "custody_released": freed}

    def service_run(self) -> Optional[dict]:
        """Detect the run thread ending and surface any crash (poller-driven)."""
        exp = self.experiment
        rt = getattr(exp, "run_thread", None) if exp is not None else None
        if rt is None:
            return None
        if rt.is_alive():
            self._run_was_alive = True
            return None
        if not self._run_was_alive:
            return None  # already handled this run's end
        self._run_was_alive = False
        exc = getattr(rt, "exc_value", None)
        if exc is not None:
            self.last_error = f"{type(exc).__name__}: {exc}"
            logger.exception(exc)
            return {"ok": False, "error": self.last_error}
        return {"ok": True, "error": None}

    # ── config refresh (owner thread) ────────────────────────────────
    def act_repull_config(self) -> None:
        self._require_experiment().update_config()

    def act_repull_scope_config(self) -> None:
        self._require_experiment().update_scope_config()

    # ── device setup + exploration (owner thread) ────────────────────
    def _device(self):
        exp = self._require_experiment()
        return exp.device

    def act_set_origin(self, refine: bool = True) -> None:
        """Set device origin at the current stage position (checklist step 1)."""
        self._device().set_origin(refine=refine)
        self._refresh_checklist()

    def act_set_second_reference(self, refine: bool = True) -> None:
        self._device().set_second_reference(refine=refine)
        self._refresh_checklist()

    def act_start_explore(self, force: bool = False) -> None:
        """Begin device exploration (mirrors explore_device_action).

        Requires origin + second reference. If a device map already exists,
        ``force`` must be True (the UI confirms the overwrite first).
        """
        device = self._device()
        if device.origin is None or device.second_reference is None:
            raise RuntimeError(
                "Set the device origin and second reference before exploring"
            )
        if self.device_explored and not force:
            raise ExploreOverwriteError(
                "A device map already exists. Exploring will overwrite it "
                "(including the copy saved to disk)."
            )
        device_map_path = os.path.join(
            self._require_experiment().experiment_folder, "device.pkl"
        )
        device.start_explore(device_map_path)
        self._explore_active = True

    def act_cancel_explore(self) -> None:
        device = self._device()
        try:
            device.cancel_explore()
            device.finish_explore()
        finally:
            self._explore_active = False
            self._refresh_checklist()

    def service_explore(self) -> Optional[dict]:
        """Finalize a completed exploration. Called from the status poller
        (off the owner thread); finish_explore is submitted to the owner thread.

        Returns an event dict when exploration finishes, else None. Mirrors
        MainYlmGui.monitor_device_explore: keep waiting while the thread is None
        (transient during save) or alive; finalize once it is done.
        """
        if not self._explore_active:
            return None
        device = getattr(self.experiment, "device", None)
        th = getattr(device, "_explore_thread", None)
        if th is None or th.is_alive():
            return None  # still running (or mid-save) — keep waiting
        self._explore_active = False
        try:
            self.call(device.finish_explore)
            complete = bool(getattr(device, "_explore_complete", False))
        except Exception as e:  # noqa: BLE001
            logger.exception(e)
            self.last_error = f"explore: {type(e).__name__}: {e}"
            return {"ok": False, "complete": False, "message": str(e)}
        self._refresh_checklist()
        return {"ok": True, "complete": complete}

    def render_device_map(self) -> bytes:
        """Render the device channel map to PNG bytes (mirrors YlmDeviceMap)."""
        import io

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        device = self._device()
        fig, ax = device.plot_channels()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", dpi=100)
        plt.close(fig)
        return buf.getvalue()

    def list_device_maps(self) -> list[str]:
        """List candidate device-map pickles under the experiment folder."""
        import glob

        folder = self._require_experiment().experiment_folder
        return sorted(glob.glob(os.path.join(folder, "**", "*.pkl"), recursive=True))

    def load_device_map(self, path: str) -> None:
        """Load a device map from disk (mirrors _load_device_map)."""
        from yeast_lifespan_machine.acquisition import positions

        exp = self._require_experiment()
        exp.device = positions.loader(path, scope=exp.scope)
        self._refresh_checklist()

    # ── busy gate for panel hardware reads ───────────────────────────
    def _busy(self) -> bool:
        """True while a run or explore thread owns the scope hardware."""
        return self._is_running() or self._explore_active

    # ── stage jog (owner thread) ─────────────────────────────────────
    # Single-click relative moves mirroring stage_controller_gui step sizes.
    def stage_position(self) -> Optional[dict]:
        # Don't read the stage over serial while the run/explore thread is using
        # it — serve the last-known position instead.
        if self._busy():
            return self._cache_stage
        pos = dict(self.scope.stage.get_position())
        pos.pop("afc", None)
        self._cache_stage = {k: round(float(v), 3) for k, v in pos.items()}
        return self._cache_stage

    def act_jog_stage(self, axis: str, step: int, direction: int) -> dict:
        if axis not in ("x", "y", "z"):
            raise ValueError(f"bad axis {axis!r}")
        step = max(0, min(2, int(step)))
        direction = 1 if int(direction) >= 0 else -1
        scope = self.scope
        if axis == "z":
            size = (0.2, 1.0, 10.0)[step]
            move_um = size * direction
        else:
            # x/y steps are fractions of the field of view (as in the widget).
            size = (0.05, 0.1, 1.0)[step]
            move_um = (
                scope.camera_sensor_shape[-1] * scope.pixel_size * size * direction
            )
        pos = dict(scope.stage.get_position())
        pos.pop("afc", None)
        pos[axis] += move_um
        scope.stage.move(**{a + "_um": p for a, p in pos.items()})
        return self.stage_position()

    # ── imaging channels (owner thread) ──────────────────────────────
    def channels_state(self) -> dict:
        scope = self.scope
        try:
            names = list(scope.channels.keys())
        except Exception:  # noqa: BLE001
            names = []
        return {
            "channels": names,
            "current": getattr(scope, "current_imaging_channel", None),
        }

    def act_set_channel(self, name: str) -> None:
        self.scope.set_imaging_channel(imaging_channel_name=name)

    # ── autofocus (owner thread) ─────────────────────────────────────
    def _autofocus(self):
        af = getattr(self.scope, "hw_autofocus", None)
        if af is None:
            raise RuntimeError("This scope has no hardware autofocus")
        return af

    def autofocus_state(self) -> Optional[dict]:
        af = getattr(self.scope, "hw_autofocus", None)
        if af is None:
            return None
        # Serial reads — skip while the run/explore thread owns the scope.
        if self._busy():
            return self._cache_af
        self._cache_af = {
            "piezo_voltage": round(float(af.get_piezo_voltage()), 3),
            "offset": int(af.get_current_offset()),
            "in_focus": bool(af.get_focus_flag()),
            "servo_enable": bool(af.get_servo_enable()),
            "laser_power": int(getattr(af, "laser_power", 0)),
        }
        return self._cache_af

    def act_set_piezo_voltage(self, value: float) -> None:
        self._autofocus().set_piezo_voltage(float(value))

    def act_set_af_offset(self, value: int) -> None:
        self._autofocus().set_offset_steps(int(value))

    def act_set_af_servo(self, enable: bool) -> None:
        self._autofocus().set_servo_enable(bool(enable))

    def act_set_af_laser(self, value: int) -> None:
        self._autofocus().set_laser_power(int(value))

    # ── microfluidics (owner thread) ─────────────────────────────────
    def _mfc(self):
        mfc = getattr(self.experiment, "microfluidics_controller", None)
        if mfc is None:
            raise RuntimeError("No microfluidics controller on this experiment")
        return mfc

    def microfluidics_state(self) -> Optional[dict]:
        mfc = getattr(self.experiment, "microfluidics_controller", None)
        if mfc is None:
            return None
        if self._busy():
            return self._cache_mfc
        reg = mfc.regulator
        try:
            n = mfc.config.regulator_n_channels
        except Exception:  # noqa: BLE001
            n = len(getattr(reg, "pressures_psi", []))
        self._cache_mfc = {
            "n_channels": n,
            "max_psi": float(getattr(reg, "max_psi", 30)),
            "pressures": [round(float(p), 2) for p in reg.pressures_psi],
        }
        return self._cache_mfc

    def act_set_pressure(self, channel: int, psi: float) -> None:
        reg = self._mfc().regulator
        reg.set_pressure(**{f"channel_{int(channel)}_psi": float(psi)})

    # ── positions (owner thread) ─────────────────────────────────────
    def positions_state(self) -> dict:
        """Origin/second-reference coords + per-channel position counts."""
        device = getattr(self.experiment, "device", None)
        if device is None:
            return {"origin": None, "second_reference": None, "channels": []}

        def _loc(channel):
            if channel is None:
                return None
            loc = getattr(channel, "location", None) or {}
            return {a: round(float(loc[a]), 2) for a in ("x", "y", "z") if a in loc}

        channels = []
        for i, ch in enumerate(device.channels):
            if ch is None:
                channels.append({"index": i, "set": False, "positions": []})
                continue
            ips = getattr(ch, "imaging_positions", []) or []
            positions = [
                {"index": j, "present": ips[j] is not None} for j in range(len(ips))
            ]
            channels.append({
                "index": i,
                "set": True,
                "marker": _loc(ch),
                "num_positions": sum(1 for p in ips if p is not None),
                "positions": positions,
            })
        return {
            "origin": _loc(device.origin),
            "second_reference": _loc(device.second_reference),
            "num_channels": device.num_channels,
            "positions_per_channel": getattr(
                self.experiment, "positions_per_mf_channel", 0
            ),
            "channels": channels,
        }

    def _channel(self, channel_idx: int):
        device = self._device()
        if not (0 <= channel_idx < len(device.channels)):
            raise RuntimeError(f"channel {channel_idx} out of range")
        ch = device.channels[channel_idx]
        if ch is None:
            raise RuntimeError(f"channel {channel_idx} is not set — explore first")
        return ch

    def act_goto_position(self, channel_idx: int, pos_idx: int) -> None:
        """Move the stage to a saved imaging position (mirrors left-click)."""
        ch = self._channel(channel_idx)
        ips = ch.imaging_positions
        if not (0 <= pos_idx < len(ips)) or ips[pos_idx] is None:
            raise RuntimeError(f"no position recorded for {channel_idx}-{pos_idx}")
        ips[pos_idx].move_to()

    def act_goto_channel_marker(self, channel_idx: int) -> None:
        """Move the stage to a channel's marker (mirrors the Marker button)."""
        self._goto_marker(self._channel(channel_idx))

    def act_goto_origin(self) -> None:
        self._goto_marker(self._device().origin)

    def act_goto_second_reference(self) -> None:
        self._goto_marker(self._device().second_reference)

    def _goto_marker(self, marker) -> None:
        if marker is None:
            raise RuntimeError("That reference position is not set")
        # z=0 when there is no hardware autofocus, else None (mirrors the widget).
        z = 0 if getattr(self.scope, "hw_autofocus", None) is None else None
        marker.move_relative_to_channel_marker(x=0, y=0, z=z)

    # ── read-only state (safe to read off-thread) ────────────────────
    def status(self) -> dict:
        """A snapshot of session/experiment state for /status and SSE.

        Reads plain attributes only (no hardware calls), so it is safe to call
        from any thread without going through the owner queue.
        """
        self._refresh_checklist()
        exp = self.experiment
        scope = self.scope
        run_thread = getattr(exp, "run_thread", None) if exp else None
        st: dict[str, Any] = {
            "mock": self.mock,
            "db_backed": self.db_backed,
            "ready": self._built.is_set(),
            "scope_name": getattr(scope, "name", None),
            "experiment_name": (
                getattr(exp.configuration, "name", None) if exp else None
            ),
            "running": bool(run_thread.is_alive()) if run_thread is not None else False,
            "live_mode": bool(getattr(scope, "live_mode", False)) if scope else False,
            "record_mode": bool(getattr(scope, "record_mode", False)) if scope else False,
            "origin_defined": self.origin_defined,
            "device_explored": self.device_explored,
            "exploring": self._explore_active,
            "last_image_path": self.last_image_path,
            "safety_faulted": self.is_safety_faulted(),
            "last_error": self.last_error,
        }
        if exp is not None:
            st["dims"] = {
                "num_t": getattr(exp, "num_t", None),
                "num_c": getattr(exp, "num_c", None),
                "num_z": getattr(exp, "num_z", None),
                "num_p": getattr(exp, "num_p", None),
                "num_channels": getattr(getattr(exp, "device", None), "num_channels", None),
            }
            try:
                # comp_idxs is a property → (t, m, p, z, c) next-incomplete tuple.
                st["comp_idxs"] = list(exp.comp_idxs)
            except Exception:  # noqa: BLE001 — not available until configured
                st["comp_idxs"] = None
        return st


# ── module singleton ────────────────────────────────────────────────
_session: Optional[AcquisitionSession] = None


def get_session() -> AcquisitionSession:
    """Return the process-wide session (raises if not started via lifespan)."""
    if _session is None:
        raise RuntimeError("AcquisitionSession is not initialized")
    return _session


def init_session() -> AcquisitionSession:
    """Build and start the singleton (called from the app lifespan)."""
    global _session
    if _session is None:
        _session = AcquisitionSession()
        _session.start()
    return _session


def close_session() -> None:
    """Tear down the singleton (called from the app lifespan)."""
    global _session
    if _session is not None:
        _session.shutdown()
        _session = None
