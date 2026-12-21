import os
import shutil
from pathlib import Path
from unittest.mock import patch

import napari
import numpy as np
import pytest
import yaml
from napari.layers import Image, Points

from cellfinder.core.train.train_yaml import (
    get_tiff_files,
    make_tiff_lists,
    parse_yaml,
)
from cellfinder.napari import sample_data
from cellfinder.napari.curation import CurationWidget
from cellfinder.napari.sample_data import load_sample


@pytest.fixture
def curation_widget(make_napari_viewer) -> CurationWidget:
    """
    Create a viewer, add the curation widget, and return the widget.
    The viewer can be accessed using ``widget.viewer``.
    """
    viewer = make_napari_viewer()
    _, widget = viewer.window.add_plugin_dock_widget(
        plugin_name="cellfinder", widget_name="Curation"
    )
    return widget


def test_add_new_training_layers(curation_widget):
    viewer = curation_widget.viewer
    layers = viewer.layers
    # Check that layers list starts off empty
    assert len(layers) == 0
    curation_widget.add_training_data()
    assert len(layers) == 2

    assert all(isinstance(layer, Points) for layer in layers)

    assert layers[0].name == "Training data (cells)"
    assert layers[1].name == "Training data (non cells)"


def test_update_voxel_size(curation_widget: CurationWidget):
    assert curation_widget.voxel_sizes == [5, 2, 2]
    curation_widget.voxel_sizes_boxes[0].setValue(3)
    curation_widget.voxel_sizes_boxes[1].setValue(4)
    curation_widget.voxel_sizes_boxes[2].setValue(5)
    assert curation_widget.voxel_sizes == [3, 4, 5]


def test_update_normalization_n_sampling_planes(
    curation_widget: CurationWidget,
):
    assert curation_widget.normalization_n_sampling_planes == 50
    curation_widget.norm_sampling_box.setValue(8)
    assert curation_widget.normalization_n_sampling_planes == 8


def test_cell_marking(curation_widget, tmp_path):
    """
    Check that marking cells and non-cells works as expected.
    """
    widget = curation_widget
    widget.add_training_data()
    viewer = widget.viewer

    cell_layer = widget.training_data_cell_layer
    non_cell_layer = widget.training_data_non_cell_layer

    # Check that no cells have been marked yet
    assert all(
        layer.data.shape == (0, 3) for layer in [cell_layer, non_cell_layer]
    )

    # Add a points layer to select points from
    points = Points(
        np.array([[16, 17, 18], [13, 14, 15]]), name="selection_points"
    )
    # Adding the layer automatically selects it in the layer list
    viewer.add_layer(points)

    # Select the first point, and add as a cell
    points.selected_data = [0]
    curation_widget.mark_as_cell()
    assert np.array_equal(cell_layer.data, np.array([[16, 17, 18]]))
    assert non_cell_layer.data.shape[0] == 0

    # Select the second point, and add as a non-cell
    points.selected_data = [1]
    curation_widget.mark_as_non_cell()
    assert np.array_equal(cell_layer.data, np.array([[16, 17, 18]]))
    assert np.array_equal(non_cell_layer.data, np.array([[13, 14, 15]]))

    # Add signal/background images to the viewer and widget
    layer_data = sample_data.load_sample()
    signal = Image(layer_data[0][0], **layer_data[0][1])
    background = Image(layer_data[1][0], **layer_data[1][1])
    widget.signal_layer = signal
    widget.background_layer = background

    widget.output_directory = tmp_path
    widget.save_training_data(prompt_for_directory=False, block=True)

    assert (tmp_path / "training.yaml").exists()
    # Check that two .tif files are saved for both cells and non_cells
    assert len(list((tmp_path / "non_cells").glob("*.tif"))) == 2
    assert len(list((tmp_path / "cells").glob("*.tif"))) == 2

    with open(tmp_path / "training.yaml", "r") as fh:
        yaml_data = yaml.safe_load(fh)

    for item in yaml_data["data"]:
        # the cube dir should be relative to yaml file not an abs path
        assert not Path(item["cube_dir"]).is_absolute()
        assert "signal_channel" in item
        assert "bg_channel" in item
        assert "type" in item
        assert "signal_mean" in item
        assert "signal_std" in item
        assert "bg_mean" in item
        assert "bg_std" in item
        assert "signal_source" in item
        assert "background_source" in item


def test_save_training_data_without_background(curation_widget, tmp_path):
    """
    Saving without a background writes single-channel cubes and a YAML
    that marks the background channel as absent.
    """
    widget = curation_widget
    widget.add_training_data()
    viewer = widget.viewer

    points = Points(
        np.array([[16, 17, 18], [13, 14, 15]]), name="selection_points"
    )
    viewer.add_layer(points)

    points.selected_data = [0]
    widget.mark_as_cell()
    points.selected_data = [1]
    widget.mark_as_non_cell()

    layer_data = sample_data.load_sample()
    widget.signal_layer = Image(layer_data[0][0], **layer_data[0][1])
    widget.background_layer = None

    widget.output_directory = tmp_path
    widget.save_training_data(prompt_for_directory=False, block=True)

    assert (tmp_path / "training.yaml").exists()
    # Only the signal channel is saved for both cells and non_cells.
    assert len(list((tmp_path / "non_cells").glob("*.tif"))) == 1
    assert len(list((tmp_path / "cells").glob("*.tif"))) == 1

    with open(tmp_path / "training.yaml") as yaml_file:
        contents = yaml.safe_load(yaml_file)
    assert all(section["bg_channel"] == -1 for section in contents["data"])

    # The training data is consumed by core training as single-channel.
    tiff_files = get_tiff_files(parse_yaml([tmp_path / "training.yaml"]))
    filenames, _ = make_tiff_lists(tiff_files)
    assert all(len(img_files) == 1 for img_files, _ in filenames)


@pytest.fixture
def valid_curation_widget(make_napari_viewer) -> CurationWidget:
    """
    Setup up a valid curation widget,
    complete with training data layers and points,
    and signal+background images.
    """
    viewer = make_napari_viewer()
    image_layers = load_sample()
    for layer in image_layers:
        viewer.add_layer(napari.layers.Image(layer[0], **layer[1]))

    num_dw = len(viewer.window.dock_widgets)
    _, curation_widget = viewer.window.add_plugin_dock_widget(
        plugin_name="cellfinder", widget_name="Curation"
    )
    assert len(viewer.window.dock_widgets) == num_dw + 1

    curation_widget.add_training_data()
    # Add a points layer to select points from
    points = Points(
        np.array([[16, 17, 18], [13, 14, 15]]), name="selection_points"
    )
    # Adding the layer automatically selects it in the layer list
    viewer.add_layer(points)

    # Select the first point, and add as a cell
    points.selected_data = [0]
    curation_widget.mark_as_cell()

    # Select the second point, and add as a non-cell
    points.selected_data = [1]
    curation_widget.mark_as_non_cell()

    curation_widget.signal_image_choice.setCurrentText("Signal")
    curation_widget.background_image_choice.setCurrentText("Background")
    curation_widget.set_signal_image()
    curation_widget.set_background_image()
    return curation_widget


def test_check_image_data_for_extraction(valid_curation_widget):
    """
    Check valid curation widget has extractable data.
    """
    assert valid_curation_widget.check_image_data_for_extraction()


def test_check_image_data_wrong_shape(valid_curation_widget):
    """
    Check curation widget shows expected user message if images don't have
    identical shape.
    """
    with patch("cellfinder.napari.curation.show_info") as show_info:
        signal_layer_with_wrong_shape = napari.layers.Image(
            np.zeros(shape=(1, 1)), name="Wrong shape"
        )
        valid_curation_widget.viewer.add_layer(signal_layer_with_wrong_shape)
        valid_curation_widget.signal_image_choice.setCurrentText("Wrong shape")
        valid_curation_widget.set_signal_image()
        valid_curation_widget.check_image_data_for_extraction()
        show_info.assert_called_once_with(
            "Please ensure both signal and background images are the "
            "same size and shape."
        )


def test_check_image_data_missing_signal(valid_curation_widget):
    """
    Check curation widget shows expected user message if signal image is
    missing.
    """
    with patch("cellfinder.napari.curation.show_info") as show_info:
        valid_curation_widget.signal_layer = None
        valid_curation_widget.check_image_data_for_extraction()
        show_info.assert_called_once_with(
            "Please ensure a signal image is loaded into napari, and "
            "selected in the sidebar. "
        )


def test_check_image_data_without_background(valid_curation_widget):
    """
    A signal image without a background is extractable.
    """
    valid_curation_widget.background_layer = None
    assert valid_curation_widget.check_image_data_for_extraction()


def test_deselect_background_resets_layer(valid_curation_widget):
    """
    Clearing the background selection drops the stale layer, so a
    single-channel run stays reachable from the sidebar.
    """
    widget = valid_curation_widget
    assert widget.background_layer is not None
    widget.background_image_choice.setCurrentText("")
    widget.set_background_image()
    assert widget.background_layer is None


def test_deselect_signal_resets_layer(valid_curation_widget):
    """
    Clearing the signal selection drops the stale layer.
    """
    widget = valid_curation_widget
    widget.signal_image_choice.setCurrentText("Signal")
    widget.set_signal_image()
    assert widget.signal_layer is not None
    widget.signal_image_choice.setCurrentText("")
    widget.set_signal_image()
    assert widget.signal_layer is None


def test_valid_widget_has_extractable_data(valid_curation_widget):
    """Check is_data_extractable works as expected
    when the widget has data.
    """
    assert valid_curation_widget.is_data_extractable()


def test_widget_without_data_is_not_extractable(curation_widget, mocker):
    """Check is_data_extractable is False and shows info when the widget
    does not have data set up.
    """
    mock_info_popup = mocker.patch("cellfinder.napari.curation.display_info")
    assert not curation_widget.is_data_extractable()
    mock_info_popup.assert_called_once()


def test_get_output_directory(valid_curation_widget):
    """Check get_output_directory returns expected value."""
    with patch(
        "cellfinder.napari.curation.QFileDialog.getExistingDirectory"
    ) as get_directory:
        get_directory.return_value = ""
        valid_curation_widget.get_output_directory()
        assert valid_curation_widget.output_directory is None

        get_directory.return_value = Path.home()
        valid_curation_widget.get_output_directory()
        assert valid_curation_widget.output_directory == Path.home()


def test_check_layer_removal_sync(valid_curation_widget):
    """
    Check that removing a layer from the viewer also removes it from the
    widget.
    """
    viewer = valid_curation_widget.viewer
    viewer.layers.select_all()
    viewer.layers.remove_selected()
    assert valid_curation_widget.signal_layer is None
    assert valid_curation_widget.background_layer is None
    assert valid_curation_widget.training_data_cell_layer is None
    assert valid_curation_widget.training_data_non_cell_layer is None


def test_training_data_does_not_exist_when_user_removes_layers(
    valid_curation_widget, mocker
):
    for layer in ("Training data (cells)", "Training data (non cells)"):
        valid_curation_widget.viewer.layers.pop(layer)

    mock_info_popup = mocker.patch("cellfinder.napari.curation.display_info")
    assert not valid_curation_widget.check_training_data_exists()
    mock_info_popup.assert_called_once()


def test_valid_widget_has_valid_training_data(valid_curation_widget):
    assert valid_curation_widget.check_training_data_exists()


def test_show_info_called_on_empty_training_layer(
    valid_curation_widget, mocker
):
    mock_info_notification = mocker.patch(
        "cellfinder.napari.curation.show_info"
    )
    valid_curation_widget.viewer.layers["Training data (non cells)"].data = (
        None
    )
    assert valid_curation_widget.check_training_data_exists()
    mock_info_notification.assert_called_once()


def test_async_save_done_only_after_cubes_written(
    valid_curation_widget, tmp_path, qtbot
):
    """
    Regression test for the async save path: the "Done" notification and the
    training.yaml file must only appear after the cubes have been written, not
    immediately when the export worker is launched.
    """
    widget = valid_curation_widget
    widget.output_directory = tmp_path

    with patch("cellfinder.napari.curation.show_info") as show_info:
        widget.save_training_data(prompt_for_directory=False, block=False)

        # Worker has only just been launched: nothing should be saved yet.
        assert show_info.call_args_list == []
        assert not (tmp_path / "training.yaml").exists()

        qtbot.waitUntil(lambda: show_info.call_count, timeout=20000)

        show_info.assert_called_once_with("Done")

    assert (tmp_path / "training.yaml").exists()
    assert len(list((tmp_path / "cells").glob("*.tif"))) == 2
    assert len(list((tmp_path / "non_cells").glob("*.tif"))) == 2


def test_curated_data_can_be_loaded(valid_curation_widget, tmp_path, qtbot):
    """
    Tests that the curated data can be loaded by training code. Both in its
    original exported location and after it has been moved elsewhere.
    """
    widget = valid_curation_widget
    widget.output_directory = tmp_path

    with patch("cellfinder.napari.curation.show_info") as show_info:
        widget.save_training_data(prompt_for_directory=False, block=False)

        assert not (tmp_path / "training.yaml").exists()

        qtbot.waitUntil(lambda: show_info.call_count, timeout=20000)

    # check that we can load the training data where it currently exists
    training_yaml = tmp_path / "training.yaml"
    src_tiffs = {f.resolve() for f in tmp_path.glob("**/*.tif")}

    assert training_yaml.exists()
    assert len(src_tiffs) == 4

    # check read tiffs are same
    yaml_contents = parse_yaml([str(training_yaml)])
    tiff_lists = get_tiff_files(yaml_contents)
    loaded_tiffs = {
        f for group in tiff_lists for im in group for f in im.img_files
    }
    for f in loaded_tiffs:
        assert Path(f).exists()

    assert {Path(f).resolve() for f in loaded_tiffs} == src_tiffs

    # now move the data and check that we can still load it
    items = os.listdir(tmp_path)
    new_place = tmp_path / "new_place"
    new_place.mkdir()
    for item in items:
        shutil.move(tmp_path / item, new_place)

    training_yaml = new_place / "training.yaml"
    moved_tiffs = {f.resolve() for f in new_place.glob("**/*.tif")}

    assert training_yaml.exists()
    assert {f.name for f in moved_tiffs} == {f.name for f in src_tiffs}

    # check read tiffs are same
    yaml_contents = parse_yaml([str(training_yaml)])
    tiff_lists = get_tiff_files(yaml_contents)
    loaded_tiffs = {
        f for group in tiff_lists for im in group for f in im.img_files
    }
    for f in loaded_tiffs:
        assert Path(f).exists()

    assert {Path(f).resolve() for f in loaded_tiffs} == moved_tiffs


def test_curated_counts(curation_widget):
    """
    Checks that the current cell count is shown in the curation cell layer
    label.
    """
    widget = curation_widget
    widget.add_training_data()
    viewer = widget.viewer

    cell_layer = widget.training_data_cell_layer
    cell_label = widget.training_data_cell_label
    non_cell_layer = widget.training_data_non_cell_layer
    non_cell_label = widget.training_data_non_cell_label

    # nothing marked yet
    assert cell_label.text() == "Training data (cells, empty)"
    assert non_cell_label.text() == "Training data (non-cells, empty)"

    # Add a points layer to select points from
    points = Points(
        np.array([[16, 17, 18], [13, 14, 15], [12, 33, 15]]),
        name="selection_points",
    )
    # Adding the layer automatically selects it in the layer list
    viewer.add_layer(points)

    # Select the first point, and add as a cell
    points.selected_data = [0]
    curation_widget.mark_as_cell()
    assert cell_label.text() == "Training data (cells, 1)"
    assert non_cell_label.text() == "Training data (non-cells, empty)"

    # Select the second point, and add as a non-cell
    points.selected_data = [1]
    curation_widget.mark_as_non_cell()
    assert cell_label.text() == "Training data (cells, 1)"
    assert non_cell_label.text() == "Training data (non-cells, 1)"

    # Select the third point, and add as a cell
    points.selected_data = [2]
    curation_widget.mark_as_cell()
    assert cell_label.text() == "Training data (cells, 2)"
    assert non_cell_label.text() == "Training data (non-cells, 1)"

    # change up the layers, both point to non-cells
    widget.training_data_cell_choice.setCurrentText(non_cell_layer.name)
    assert cell_label.text() == "Training data (cells, 1)"
    assert non_cell_label.text() == "Training data (non-cells, 1)"

    # now non-cells points to cells, they are flipped
    widget.training_data_non_cell_choice.setCurrentText(cell_layer.name)
    assert cell_label.text() == "Training data (cells, 1)"
    assert non_cell_label.text() == "Training data (non-cells, 2)"

    # now check deleting points reverts to empty
    non_cell_layer.remove([0])
    assert cell_label.text() == "Training data (cells, empty)"
    assert non_cell_label.text() == "Training data (non-cells, 2)"

    cell_layer.remove([0])
    assert cell_label.text() == "Training data (cells, empty)"
    assert non_cell_label.text() == "Training data (non-cells, 1)"

    cell_layer.remove([0])
    assert cell_label.text() == "Training data (cells, empty)"
    assert non_cell_label.text() == "Training data (non-cells, empty)"
