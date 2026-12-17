import os
import sys

import napari
import numpy as np
from napari.utils.notifications import show_info
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QWidget,
)

from ._util import patch_worker_for_coverage

running_coverage = (
    "coverage" in sys.modules or "pytest" in sys.modules
)  # detect if coverage is running to enable correct handling of QThreads


def available_cpus():
    """Number of CPUs that this process can use (at least 1)."""
    process_cpu_count = getattr(os, "process_cpu_count", None)  # >= 3.13
    if process_cpu_count is not None:
        return process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def connect_visibility_to_checkbox(
    state, widget1, widget2=None, inverse=False
):
    widget1.setVisible(state ^ inverse)
    if widget2 is not None:
        widget2.setVisible(state ^ inverse)


TOOLTIP_IMAGE = "Image layer to be registered/transformed."
TOOLTIP_TRANSFORMATION = "Type of applied transformation."
TOOLTIP_REFERENCE_IMAGE = """Reference image for registration
* Previous frame: Aligns each frame (image) to its previous frame in the stack
* Mean (all frames): Aligns each frame (image) to the average of all images in the stack
* Mean (first n frames): Aligns each frame (image) to the first frame in the stack -
   if "First n frames for reference" is > 1, then each frame is aligned to the
   mean of the first n frames of the stack, where n is the selected value."""  # noqa: E501
TOOLTIP_MOVING_AVERAGE = """If moving_average is greater than 1, a moving average of the stack is first
created (using a subset size of moving_average) before registration."""  # noqa: E501
TOOLTIP_N_FRAMES = """If reference is 'first', then this parameter specifies the
number of frames from the beginning of the stack that should
be averaged to yield the reference image."""  # noqa: E501
TOOLTIP_THREADS = """Number of threads that register and transform the frames.
More threads are faster and need more memory (per thread about 14 images
of the frame size in double precision). The result does not depend on
the number of threads."""  # noqa: E501
TOOLTIP_TRANSFORMATION_MATRIX = (
    "Transformation matrices can be saved to "
    "or loaded from a file for permanent storage."
)
TOOLTIP_TRANSFORMATION_MATRIX_SAVE = "Save transformation matrices to a file."
TOOLTIP_TRANSFORMATION_MATRIX_LOAD = (
    "Load transformation matrices from a file."
)
TOOLTIP_TRANSFORMATION_MATRIX_STATUS = (
    "Source of currently loaded transformation matrices."
)
TOOLTIP_REGISTER = "Register the selected stack without transforming it."
TOOLTIP_TRANSFORM = (
    "Transform the selected stack using the "
    "currently loaded transformation matrices."
)
TOOLTIP_REGISTER_TRANSFORM = "Register and transform the selected stack."


class PystackregWidget(QWidget):
    REFERENCES = {
        "previous": "Previous frame",
        "mean": "Mean (all frames)",
        "first": "Mean (first n frames)",
    }

    TRANSFORMATIONS = {
        "translation": "Translation",
        "rigid_body": "Rigid Body",
        "scaled_rotation": "Scaled Rotation",
        "affine": "Affine",
        "bilinear": "Bilinear",
    }

    MESSAGES = {
        "register": "Registered image",
        "transform": "Transformed image",
        "register_transform": "Registered & transformed image",
    }

    # (label, finished frames, total frames); emitted by the worker thread
    # and delivered by Qt in the GUI thread
    progress_changed = Signal(str, int, int)

    def __init__(self, napari_viewer):
        super().__init__()
        self.viewer = napari_viewer

        self.viewer.layers.events.inserted.connect(self._on_layer_change)
        self.viewer.layers.events.removed.connect(self._on_layer_change)

        # Parameters
        self.tmats = None
        self.worker = None
        self._job = None  # description of the running job, None if idle
        self.progress_changed.connect(self._on_progress)

        layout = QFormLayout()
        self.setLayout(layout)

        # Raw data layer
        self.image = QComboBox()
        self.image.setToolTip(TOOLTIP_IMAGE)
        self.image.currentIndexChanged.connect(self._image_onchange)
        label = QLabel("Image Stack")
        label.setToolTip(TOOLTIP_IMAGE)
        layout.addRow(label, self.image)

        # Transformation
        self.transformation = QComboBox()
        self.transformation.setToolTip(TOOLTIP_TRANSFORMATION)
        for k, v in self.TRANSFORMATIONS.items():
            self.transformation.addItem(v, k)

        self.transformation.setCurrentText("Affine")
        self.transformation.currentIndexChanged.connect(
            self._transformation_onchange
        )
        label = QLabel("Transformation")
        label.setToolTip(TOOLTIP_TRANSFORMATION)
        layout.addRow(label, self.transformation)

        # Reference
        self.reference = QComboBox()
        self.reference.setToolTip(TOOLTIP_REFERENCE_IMAGE)
        for k, v in self.REFERENCES.items():
            self.reference.addItem(v, k)
        self.reference.setCurrentText("Previous frame")
        self.reference.currentIndexChanged.connect(self._reference_onchange)
        label = QLabel("Reference frame")
        label.setToolTip(TOOLTIP_REFERENCE_IMAGE)
        layout.addRow(label, self.reference)

        # N Frames
        self.n_frames = QSpinBox()
        self.n_frames.setVisible(False)
        self.n_frames.setMinimum(1)
        self.n_frames.setMaximum(1)
        self.n_frames.setToolTip(TOOLTIP_N_FRAMES)
        self.n_frames_label = QLabel("First n frames for reference")
        self.n_frames_label.setVisible(False)
        self.n_frames_label.setToolTip(TOOLTIP_N_FRAMES)
        layout.addRow(self.n_frames_label, self.n_frames)

        # Perform moving average
        self.perform_moving_average = QCheckBox(
            "Moving-average stack before register"
        )
        self.perform_moving_average.setChecked(False)
        self.perform_moving_average.setToolTip(TOOLTIP_MOVING_AVERAGE)
        self.perform_moving_average.toggled.connect(
            lambda checked: connect_visibility_to_checkbox(
                checked, self.moving_average_label, self.moving_average
            )
        )
        layout.addRow(self.perform_moving_average)

        self.moving_average_label = QLabel("Frames in moving average")
        self.moving_average_label.setVisible(False)
        self.moving_average_label.setToolTip(TOOLTIP_MOVING_AVERAGE)
        self.moving_average = QSpinBox()
        self.moving_average.setVisible(False)
        self.moving_average.setMinimum(1)
        self.moving_average.setMaximum(1)
        self.moving_average.setToolTip(TOOLTIP_MOVING_AVERAGE)
        layout.addRow(self.moving_average_label, self.moving_average)

        # Threads
        self.n_jobs = QSpinBox()
        self.n_jobs.setMinimum(1)
        self.n_jobs.setMaximum(available_cpus())
        self.n_jobs.setValue(1)
        self.n_jobs.setToolTip(TOOLTIP_THREADS)
        label = QLabel("Threads")
        label.setToolTip(TOOLTIP_THREADS)
        layout.addRow(label, self.n_jobs)

        # Transformation Matrix from/to file
        self.tmat_label = QLabel("Transformation matrix file")
        self.tmat_label.setToolTip(TOOLTIP_TRANSFORMATION_MATRIX)
        self.tmat_buttons_layout = QHBoxLayout()

        self.btn_tmat_load = QPushButton("Load")
        self.btn_tmat_save = QPushButton("Save")
        self.btn_tmat_save.setEnabled(False)
        self.btn_tmat_save.setToolTip(TOOLTIP_TRANSFORMATION_MATRIX_SAVE)
        self.btn_tmat_load.setToolTip(TOOLTIP_TRANSFORMATION_MATRIX_LOAD)
        self.btn_tmat_save.clicked.connect(self._btn_save_tmat_onclick)
        self.btn_tmat_load.clicked.connect(self._btn_load_tmat_onclick)

        self.tmat_buttons_layout.addWidget(self.btn_tmat_load)
        self.tmat_buttons_layout.addWidget(self.btn_tmat_save)

        layout.addRow(self.tmat_label, self.tmat_buttons_layout)

        # Transformation Matrix Status
        self.status = QLabel("None")
        self.status.setToolTip(TOOLTIP_TRANSFORMATION_MATRIX_STATUS)
        label = QLabel("Current transformation matrix")
        label.setToolTip(TOOLTIP_TRANSFORMATION_MATRIX_STATUS)
        layout.addRow(label, self.status)

        # Buttons
        self.btn_register = QPushButton("Register")
        self.btn_transform = QPushButton("Transform")
        self.btn_register_transform = QPushButton("Register && Transform")

        self.btn_register.setToolTip(TOOLTIP_REGISTER)
        self.btn_transform.setToolTip(TOOLTIP_TRANSFORM)
        self.btn_register_transform.setToolTip(TOOLTIP_REGISTER_TRANSFORM)

        self.btn_register.clicked.connect(self._btn_register_onclick)
        self.btn_transform.clicked.connect(self._btn_transform_onclick)
        self.btn_register_transform.clicked.connect(
            self._btn_register_transform_onclick
        )

        layout.addRow(self.btn_register)
        layout.addRow(self.btn_transform)
        layout.addRow(self.btn_register_transform)

        # Progress bar
        self.pbar_label = QLabel()
        self.pbar = QProgressBar()
        self.pbar.setVisible(False)
        layout.addRow(self.pbar_label, self.pbar)

        self._on_layer_change(None)

    def _save_tmat(self, filename):
        np.save(filename, self.tmats)

    def _load_tmat(self, filename):
        tmats = np.load(filename)

        if (
            len(tmats.shape) != 3
            or tmats.shape[1] not in [3, 4]
            or tmats.shape[2] not in [3, 4]
        ):
            raise ValueError("Invalid transformation matrix file")

        self.tmats = tmats

    def _btn_save_tmat_onclick(self, value: bool):
        fname = QFileDialog.getSaveFileName(
            self, "Save transformation matrices to file", filter="*.npy"
        )[0]
        if not fname:  # dialog was cancelled
            return
        self._save_tmat(fname)
        show_info("Saved transformation matrices to file")

    def _btn_load_tmat_onclick(self, value: bool):
        fname = QFileDialog.getOpenFileName(
            self, "Open transformation matrix file", filter="*.npy"
        )[0]
        if not fname:  # dialog was cancelled
            return

        try:
            self._load_tmat(fname)
        except Exception:
            show_info(f"Could not load transformation matrix from {fname}")
            return

        self.status.setText(f'Loaded from "{os.path.basename(fname)}"')

        # if image is open we can now transform it
        self._update_buttons()
        show_info("Loaded transformation matrices from file")

    def _transformation_onchange(self, value: str):
        def without(d, key):
            new_d = d.copy()
            new_d.pop(key)
            return new_d

        if self.transformation.currentData() == "bilinear":
            refs = without(self.REFERENCES, "previous")
        else:
            refs = self.REFERENCES

        self.reference.clear()
        for k, v in refs.items():
            self.reference.addItem(v, k)

    def _update_buttons(self):
        """Enable the buttons that can be used in the current state."""
        idle = self._job is None
        has_image = self.image.count() > 0
        has_tmats = self.tmats is not None

        self.btn_register.setEnabled(idle and has_image)
        self.btn_transform.setEnabled(idle and has_image and has_tmats)
        self.btn_register_transform.setEnabled(idle and has_image)
        self.btn_tmat_load.setEnabled(idle)
        self.btn_tmat_save.setEnabled(idle and has_tmats)

    def _btn_register_onclick(self, value: bool):
        self._run("register")

    def _btn_transform_onclick(self, value: bool):
        self._run("transform")

    def _btn_register_transform_onclick(self, value: bool):
        self._run("register_transform")

    def _reference_onchange(self, value: str):
        visible = self.reference.currentData() == "first"
        self.n_frames.setVisible(visible)
        self.n_frames_label.setVisible(visible)

    def _image_onchange(self, value):
        if self.image.currentData() is None:
            return
        self.n_frames.setMaximum(self.image.currentData().shape[0])
        self.moving_average.setMaximum(self.image.currentData().shape[0])

    def _on_layer_change(self, e):
        self.image.clear()
        for x in self.viewer.layers:
            if (
                isinstance(x, napari.layers.image.image.Image)
                and len(x.data.shape) > 2
            ):
                self.image.addItem(x.name, x.data)

        self._update_buttons()

    def _run(self, action):
        from napari.qt import thread_worker
        from pystackreg import StackReg

        if self._job is not None:
            raise RuntimeError("A registration is already running")

        transformations = {
            "translation": StackReg.TRANSLATION,
            "rigid_body": StackReg.RIGID_BODY,
            "scaled_rotation": StackReg.SCALED_ROTATION,
            "affine": StackReg.AFFINE,
            "bilinear": StackReg.BILINEAR,
        }

        transformation = self.transformation.currentData()
        moving_average = (
            self.moving_average.value()
            if self.perform_moving_average.isChecked()
            else 1
        )

        n_frames = self.n_frames.value()
        n_jobs = self.n_jobs.value()
        reference = self.reference.currentData()

        if reference not in self.REFERENCES:
            raise ValueError(f'Unknown reference "{reference}"')

        image = self.image.currentData()
        tmats = self.tmats
        register = action in ["register", "register_transform"]
        transform = action in ["transform", "register_transform"]

        def report(label):
            def progress_callback(current_iteration, end_iteration):
                self.progress_changed.emit(
                    label, current_iteration, end_iteration
                )

            return progress_callback

        @thread_worker(start_thread=False)
        def _register_stack():
            # Runs in a worker thread and must therefore not touch any
            # widget: progress is reported through a signal and the result
            # is applied in _on_returned(), both in the GUI thread.
            stack = np.asarray(image)
            sr = StackReg(transformations[transformation])
            matrices = tmats

            if register:
                matrices = sr.register_stack(
                    stack,
                    reference=reference,
                    n_frames=n_frames,
                    moving_average=moving_average,
                    progress_callback=report("Registering..."),
                    # the frames are along the first axis of the layer,
                    # as napari shows them; there is no axis to choose
                    suppress_axis_warning=True,
                    n_jobs=n_jobs,
                )

            out = None
            if transform:
                if np.issubdtype(stack.dtype, np.integer):
                    # keep the dtype of the input (rounded and clipped)
                    out = np.empty(stack.shape, dtype=stack.dtype)

                out = sr.transform_stack(
                    stack,
                    tmats=matrices,
                    out=out,
                    progress_callback=report("Transforming..."),
                    n_jobs=n_jobs,
                )

            return matrices, out

        self.worker = _register_stack()

        if running_coverage:
            # workaround for coverage, which does not detect QThread properly
            # see https://github.com/nedbat/coveragepy/issues/686
            patch_worker_for_coverage(self.worker)
        self.worker.returned.connect(self._on_returned)
        self.worker.finished.connect(self._on_finished)

        self._job = {
            "action": action,
            "register": register,
            "image_name": self.image.itemText(self.image.currentIndex()),
            "transformation_name": self.TRANSFORMATIONS[transformation],
        }
        self._update_buttons()

        # busy indicator until the first frame is done
        self.pbar_label.setText("")
        self.pbar.setRange(0, 0)
        self.pbar_label.setVisible(True)
        self.pbar.setVisible(True)

        self.worker.start()

    def _on_progress(self, label: str, current: int, total: int):
        self.pbar_label.setText(label)
        self.pbar.setRange(0, total)
        self.pbar.setValue(current)

    def _on_returned(self, result):
        """Apply the result of a job that finished without an error."""
        job = self._job
        tmats, image = result

        if job["register"]:
            self.tmats = tmats
            self.status.setText(
                f'Registered "{job["image_name"]}" '
                f"[{job['transformation_name']}]"
            )

        if image is not None:
            layer_name = (
                f"Registered {job['image_name']} "
                f"({job['transformation_name']})"
            )
            self.viewer.add_image(data=image, name=layer_name)

        show_info(self.MESSAGES[job["action"]])

    def _on_finished(self):
        """Called after every job, also after one that raised an error."""
        self._job = None
        self.pbar_label.setVisible(False)
        self.pbar.setVisible(False)
        self._update_buttons()
