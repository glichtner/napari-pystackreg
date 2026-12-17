import urllib

import numpy as np
import pytest
from pystackreg import StackReg
from pystackreg.util import to_int_dtype
from qtpy.QtWidgets import QFileDialog
from skimage.io import imread

from napari_pystackreg._widget import PystackregWidget


@pytest.fixture
def tmat_affine():
    return np.array(
        [
            [
                [1.00000000e00, 0.00000000e00, 0.00000000e00],
                [0.00000000e00, 1.00000000e00, 0.00000000e00],
                [0.00000000e00, 0.00000000e00, 1.00000000e00],
            ],
            [
                [1.00327383e00, 1.00409592e-03, -2.77260757e-01],
                [6.52154262e-03, 1.00198109e00, -9.27958555e00],
                [0.00000000e00, 0.00000000e00, 1.00000000e00],
            ],
            [
                [1.00434291e00, 1.80028728e-03, -6.98943586e-01],
                [5.11504239e-03, 1.00555095e00, -1.46606912e01],
                [0.00000000e00, 0.00000000e00, 1.00000000e00],
            ],
            [
                [1.00548261e00, 3.08229662e-03, -1.50848770e00],
                [6.87533874e-03, 1.00312839e00, -1.62587482e01],
                [0.00000000e00, 0.00000000e00, 1.00000000e00],
            ],
            [
                [1.01111931e00, -4.59974358e-03, -1.63623073e-01],
                [4.97994811e-03, 1.00112324e00, -1.27392648e01],
                [0.00000000e00, 0.00000000e00, 1.00000000e00],
            ],
        ]
    )


def np_school_round(x):
    """
    Rounding function that always round .5 value up (as opposed to standard
    python/numpy behaviour, which round .5 values to the next even number.
    This function here mimics the behavior of ImageJ for comparability of
    StackReg/TurboReg registrations from ImageJ and pystackreg.

    :param x: (float) number
    :return: (float) rounded number (.5 always rounded up)
    """
    x = np.array(x)
    r = x.copy()
    idx = x - np.floor(x) < 0.5
    r[idx] = np.floor(x[idx])
    r[~idx] = np.ceil(x[~idx])

    return r


def to_uint16(img):
    return np_school_round(img.clip(min=0, max=65535)).astype(np.uint16)


def load_file(tmp_path_factory, suffix):
    base_url = r"https://github.com/glichtner/pystackreg/raw/master/examples/data/pc12-{}.tif"  # noqa: E501

    url = base_url.format(suffix)
    fname = tmp_path_factory.mktemp("data") / f"{suffix}.tif"
    urllib.request.urlretrieve(url, fname)

    return imread(fname)


@pytest.fixture(scope="session")
def stack_unregistered(tmp_path_factory):
    yield load_file(tmp_path_factory, "unreg")


@pytest.fixture
def messages(monkeypatch):
    """Messages that the widget shows with show_info()."""
    shown = []
    monkeypatch.setattr("napari_pystackreg._widget.show_info", shown.append)
    return shown


def test_pystackreg_widget_no_layer(
    monkeypatch,
    tmp_path,
    qtbot,
    make_napari_viewer,
    stack_unregistered,
    stack_affine,
    tmat_affine,
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    assert widget.btn_register.isEnabled() is True

    # remove the layer
    viewer.layers.clear()

    assert widget.btn_register.isEnabled() is False


@pytest.fixture(
    params=[
        "translation",
        "rigid_body",
        "scaled_rotation",
        "affine",
        "bilinear",
    ]
)
def stack(request, tmp_path_factory):
    return {
        "transformation": request.param,
        "registered": load_file(
            tmp_path_factory, "reg-" + request.param.replace("_", "-")
        ),
    }


@pytest.fixture
def stack_affine(tmp_path_factory):
    return load_file(tmp_path_factory, "reg-affine")


def wait_for_job(qtbot, widget):
    # the job is over when the widget has processed the worker's signals
    qtbot.waitUntil(lambda: widget._job is None, timeout=30000)


def worker_function(qtbot, widget, func):
    func(True)
    wait_for_job(qtbot, widget)


def register_image(qtbot, widget):
    worker_function(qtbot, widget, widget._btn_register_onclick)


def transform_image(qtbot, widget):
    worker_function(qtbot, widget, widget._btn_transform_onclick)


def register_transform_image(qtbot, widget):
    worker_function(qtbot, widget, widget._btn_register_transform_onclick)


def test_pystackreg_widget(
    qtbot, make_napari_viewer, stack_unregistered, stack
):
    viewer = make_napari_viewer()
    viewer.add_image(stack_unregistered)

    widget = PystackregWidget(viewer)

    transformations = [
        widget.transformation.itemData(i)
        for i in range(widget.transformation.count())
    ]
    references = [
        widget.reference.itemData(i) for i in range(widget.reference.count())
    ]

    widget.transformation.setCurrentIndex(
        transformations.index(stack["transformation"])
    )
    if stack["transformation"] == "bilinear":
        references.remove("previous")
        widget.reference.setCurrentIndex(references.index("first"))

    register_transform_image(qtbot, widget)

    np.testing.assert_array_equal(viewer.layers[0].data, stack_unregistered)
    np.testing.assert_allclose(
        to_uint16(viewer.layers[1].data),
        to_uint16(stack["registered"]),
        rtol=1e-7,
        atol=1,
    )


def _setup_viewer(make_napari_viewer, stack_unregistered):
    viewer = make_napari_viewer()
    viewer.add_image(stack_unregistered)

    widget = PystackregWidget(viewer)

    transformations = [
        widget.transformation.itemData(i)
        for i in range(widget.transformation.count())
    ]

    widget.transformation.setCurrentIndex(transformations.index("affine"))

    return viewer, widget


def test_pystackreg_widget_invalid_reference(
    qtbot, make_napari_viewer, stack_unregistered, stack_affine
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    widget.reference.addItem("invalid", "invalid")
    references = [
        widget.reference.itemData(i) for i in range(widget.reference.count())
    ]
    widget.reference.setCurrentIndex(references.index("invalid"))

    with pytest.raises(ValueError, match='Unknown reference "invalid"'):
        widget._btn_register_transform_onclick(True)


def test_pystackreg_widget_moving_average(
    qtbot, make_napari_viewer, stack_unregistered
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    n_mov_avg = 3

    widget.perform_moving_average.setChecked(True)

    widget.moving_average.setValue(n_mov_avg)

    register_transform_image(qtbot, widget)

    np.testing.assert_array_equal(viewer.layers[0].data, stack_unregistered)

    # The first frame starts the chain of registrations to the previous
    # frame and is not moved (up to 0.1.4 it was registered to the last
    # frame of the stack, which displaced the whole result).
    np.testing.assert_array_equal(widget.tmats[0], np.identity(3))

    sr = StackReg(StackReg.AFFINE)
    reg = sr.register_transform_stack(
        stack_unregistered, reference="previous", moving_average=n_mov_avg
    )

    np.testing.assert_allclose(
        to_uint16(viewer.layers[1].data),
        to_uint16(reg),
        atol=1,
    )


def test_pystackreg_widget_reference_mean(
    qtbot, make_napari_viewer, stack_unregistered, stack_affine
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    references = [
        widget.reference.itemData(i) for i in range(widget.reference.count())
    ]

    widget.reference.setCurrentIndex(references.index("mean"))

    register_transform_image(qtbot, widget)

    assert len(viewer.layers) == 2

    np.testing.assert_array_equal(viewer.layers[0].data, stack_unregistered)

    # todo: add comparison for affine transformation to mean reference


def test_pystackreg_widget_register_transform_buttons(
    qtbot, make_napari_viewer, stack_unregistered, stack_affine
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    # Transform button should be disabled
    assert widget.btn_transform.isEnabled() is False

    register_image(qtbot, widget)

    # Transform button should be enabled now (after registration)
    assert widget.btn_transform.isEnabled() is True

    # but there should still be only one layer
    assert len(viewer.layers) == 1

    # Perform transformation
    transform_image(qtbot, widget)

    # Now there should be two layers (one each for unregisterd, registered)
    assert len(viewer.layers) == 2

    np.testing.assert_array_equal(viewer.layers[0].data, stack_unregistered)
    np.testing.assert_allclose(
        to_uint16(viewer.layers[1].data),
        to_uint16(stack_affine),
        rtol=1e-7,
        atol=1,
    )


def test_pystackreg_widget_tmat_file(
    monkeypatch,
    tmp_path,
    qtbot,
    make_napari_viewer,
    stack_unregistered,
    stack_affine,
    tmat_affine,
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    assert widget.btn_tmat_save.isEnabled() is False

    register_image(qtbot, widget)

    assert widget.btn_tmat_save.isEnabled() is True
    tmat_fname = tmp_path / "test.npy"

    # patch QFileDialog.getSaveFileName which would open a modal dialog
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *args, **kwargs: (tmat_fname, "tmat"),
    )

    # save the transformation matrix to file
    widget._btn_save_tmat_onclick(True)

    # Transformation matrix file should have been saved
    assert tmat_fname.exists()

    # assert that the correct content was written to file
    tmats = np.load(tmat_fname)
    np.testing.assert_allclose(tmats, tmat_affine, rtol=1e-7, atol=1)

    # get a clean viewer without a transformation matrix
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    assert widget.btn_tmat_save.isEnabled() is False
    assert widget.btn_transform.isEnabled() is False

    # patch QFileDialog.getOpenFileName which would open a modal dialog
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (tmat_fname, "tmat"),
    )
    widget._btn_load_tmat_onclick(True)

    assert widget.btn_tmat_save.isEnabled() is True
    assert widget.btn_transform.isEnabled() is True

    np.testing.assert_allclose(widget.tmats, tmat_affine, rtol=1e-7, atol=1)

    # Perform transformation
    transform_image(qtbot, widget)

    # Now there should be two layers (one each for unregistered, registered)
    assert len(viewer.layers) == 2

    np.testing.assert_array_equal(viewer.layers[0].data, stack_unregistered)
    np.testing.assert_allclose(
        to_uint16(viewer.layers[1].data),
        to_uint16(stack_affine),
        rtol=1e-7,
        atol=1,
    )


def test_pystackreg_widget_invalid_tmat_file(
    monkeypatch,
    tmp_path,
    qtbot,
    make_napari_viewer,
    stack_unregistered,
    stack_affine,
    tmat_affine,
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    tmat_fname = tmp_path / "test.npy"
    tmats = np.zeros(shape=(5, 5, 5))
    np.save(tmat_fname, tmats)

    # patch QFileDialog.getOpenFileName which would open a modal dialog
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (tmat_fname, "tmat"),
    )
    widget._btn_load_tmat_onclick(True)

    assert widget.btn_tmat_save.isEnabled() is False
    assert widget.btn_transform.isEnabled() is False


@pytest.mark.parametrize("n_mov_avg", [1, 3])
@pytest.mark.parametrize("reference", ["previous", "first", "mean"])
def test_pystackreg_widget_matrices_match_pystackreg(
    qtbot, make_napari_viewer, stack_unregistered, reference, n_mov_avg
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    references = [
        widget.reference.itemData(i) for i in range(widget.reference.count())
    ]
    widget.reference.setCurrentIndex(references.index(reference))

    if n_mov_avg > 1:
        widget.perform_moving_average.setChecked(True)
        widget.moving_average.setValue(n_mov_avg)

    register_image(qtbot, widget)

    sr = StackReg(StackReg.AFFINE)
    tmats = sr.register_stack(
        stack_unregistered, reference=reference, moving_average=n_mov_avg
    )

    np.testing.assert_array_equal(widget.tmats, tmats)


@pytest.mark.parametrize(
    "dtype,expected", [(np.uint16, np.uint16), (np.float32, np.float64)]
)
def test_pystackreg_widget_output_dtype(
    qtbot, make_napari_viewer, stack_unregistered, dtype, expected
):
    stack = stack_unregistered.astype(dtype)
    viewer, widget = _setup_viewer(make_napari_viewer, stack)

    register_transform_image(qtbot, widget)

    sr = StackReg(StackReg.AFFINE)
    reg = sr.register_transform_stack(stack, reference="previous")

    assert viewer.layers[1].data.dtype == expected
    np.testing.assert_array_equal(
        viewer.layers[1].data, to_int_dtype(reg, dtype)
    )


def test_pystackreg_widget_busy(
    qtbot, make_napari_viewer, stack_unregistered, messages
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    buttons = [
        widget.btn_register,
        widget.btn_register_transform,
        widget.btn_tmat_load,
    ]

    widget._btn_register_onclick(True)

    # the job has been started; its result is not processed before the event
    # loop runs
    assert not any(button.isEnabled() for button in buttons)
    assert not widget.pbar.isHidden()
    assert messages == []

    with pytest.raises(RuntimeError, match="already running"):
        widget._btn_register_onclick(True)

    wait_for_job(qtbot, widget)

    assert all(button.isEnabled() for button in buttons)
    assert widget.btn_transform.isEnabled() is True
    assert widget.btn_tmat_save.isEnabled() is True
    assert widget.pbar.isHidden()
    assert messages == ["Registered image"]


def test_pystackreg_widget_failed_job(
    monkeypatch,
    tmp_path,
    qtbot,
    make_napari_viewer,
    stack_unregistered,
    messages,
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    # matrices for a stack with one frame more than the image has
    tmat_fname = tmp_path / "test.npy"
    np.save(tmat_fname, np.zeros((len(stack_unregistered) + 1, 3, 3)))
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (tmat_fname, "tmat"),
    )
    widget._btn_load_tmat_onclick(True)
    assert widget.btn_transform.isEnabled() is True
    messages.clear()

    # the error of the worker is raised again in the main thread
    with qtbot.capture_exceptions() as exceptions:
        transform_image(qtbot, widget)

    assert len(exceptions) == 1
    assert exceptions[0][0] is ValueError
    assert "does not match stack length" in str(exceptions[0][1])

    # no result and no message of success, and the widget can be used again
    assert len(viewer.layers) == 1
    assert messages == []
    assert widget.btn_transform.isEnabled() is True
    assert widget.pbar.isHidden()


def test_pystackreg_widget_tmat_dialog_cancelled(
    monkeypatch,
    tmp_path,
    qtbot,
    make_napari_viewer,
    stack_unregistered,
    messages,
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    register_image(qtbot, widget)
    messages.clear()
    tmats = widget.tmats
    status = widget.status.text()

    # a cancelled file dialog returns an empty file name
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *args, **kwargs: ("", "")
    )
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *args, **kwargs: ("", "")
    )

    widget._btn_save_tmat_onclick(True)
    assert list(tmp_path.iterdir()) == []

    widget._btn_load_tmat_onclick(True)
    assert widget.tmats is tmats
    assert widget.status.text() == status

    assert messages == []


def test_pystackreg_widget_threads_default(
    make_napari_viewer, stack_unregistered
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    assert widget.n_jobs.value() == 1
    assert widget.n_jobs.maximum() >= 1


@pytest.mark.parametrize("n_threads", [1, 4])
@pytest.mark.parametrize("reference", ["previous", "first", "mean"])
def test_pystackreg_widget_threads(
    qtbot, make_napari_viewer, stack_unregistered, reference, n_threads
):
    viewer, widget = _setup_viewer(make_napari_viewer, stack_unregistered)

    references = [
        widget.reference.itemData(i) for i in range(widget.reference.count())
    ]
    widget.reference.setCurrentIndex(references.index(reference))

    # also on a machine with fewer CPUs
    widget.n_jobs.setMaximum(n_threads)
    widget.n_jobs.setValue(n_threads)

    register_transform_image(qtbot, widget)

    # the result of the sequential computation
    sr = StackReg(StackReg.AFFINE)
    tmats = sr.register_stack(stack_unregistered, reference=reference)
    reg = sr.transform_stack(stack_unregistered)

    np.testing.assert_array_equal(widget.tmats, tmats)
    np.testing.assert_array_equal(
        viewer.layers[1].data, to_int_dtype(reg, stack_unregistered.dtype)
    )
