from functools import partial
from pathlib import Path
from typing import List, Optional, Tuple

import napari
import numpy as np
import tifffile
from brainglobe_napari_io.cellfinder.utils import convert_layer_to_cells
from brainglobe_utils.cells.cells import Cell
from brainglobe_utils.general.system import delete_directory_contents
from brainglobe_utils.IO.yaml import save_yaml
from magicgui.widgets import ProgressBar
from napari.qt.threading import thread_worker
from napari.utils.notifications import show_info
from qt_niu.dialog import display_info, display_warning
from qt_niu.interaction import (
    add_button,
    add_combobox,
    add_float_box,
    add_int_box,
)
from qtpy import QtCore
from qtpy.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QLabel,
    QWidget,
)

from cellfinder.core.classify.cube_generator import (
    CuboidArrayDataset,
    CuboidBatchSampler,
)
from cellfinder.core.tools.image_processing import dataset_mean_std

# Constants used throughout
WINDOW_HEIGHT = 750
WINDOW_WIDTH = 1500
COLUMN_WIDTH = 150

NO_BACKGROUND_CHANNEL = -1


class CurationWidget(QWidget):
    """
    Voxel size parameters are in z, y, x order.
    """

    def __init__(
        self,
        viewer: napari.viewer.Viewer,
        cube_depth: int = 20,
        cube_width: int = 50,
        cube_height: int = 50,
        network_voxel_sizes: Tuple[int, int, int] = (5, 1, 1),
        n_free_cpus: int = 2,
        save_empty_cubes: bool = False,
        max_ram=None,
    ):
        super(CurationWidget, self).__init__()

        self.non_cells_to_extract: list[Cell] = []
        self.cells_to_extract: list[Cell] = []

        self.cube_depth = cube_depth
        self.cube_width = cube_width
        self.cube_height = cube_height
        self.network_voxel_sizes = network_voxel_sizes
        self.n_free_cpus = n_free_cpus
        self.save_empty_cubes = save_empty_cubes
        self.max_ram = max_ram
        self.voxel_sizes = [5, 2, 2]
        self.normalization_n_sampling_planes = 50
        self.batch_size = 64
        self.viewer = viewer

        self.signal_layer = None
        self.background_layer = None
        self.training_data_cell_layer = None
        self.training_data_non_cell_layer = None

        self.image_layer_names = self._get_layer_names()
        self.point_layer_names = self._get_layer_names(
            layer_type=napari.layers.Points
        )

        self.output_directory: Optional[Path] = None

        self.setup_main_layout()
        self.setup_keybindings()

        @self.viewer.layers.events.connect
        def update_layer_list(v: napari.viewer.Viewer):
            """
            Update internal list of layers whenever the napari layers list
            is updated.
            """
            self.image_layer_names = self._get_layer_names()
            self.point_layer_names = self._get_layer_names(
                layer_type=napari.layers.Points
            )
            self._update_combobox_options(
                self.signal_image_choice, self.image_layer_names
            )
            self._update_combobox_options(
                self.background_image_choice, self.image_layer_names
            )
            self._update_combobox_options(
                self.training_data_cell_choice, self.point_layer_names
            )
            self._update_combobox_options(
                self.training_data_non_cell_choice, self.point_layer_names
            )

        @self.viewer.layers.events.removed.connect
        def _remove_selection_layers(event: QtCore.QEvent):
            """
            Set the internal training data cell and non-cell layers to
            None when they are removed from the napari viewer GUI. The
            signal and background layers are reset through their combobox
            callbacks (`set_signal_image` / `set_background_image`).
            """
            if event.value == self.training_data_cell_layer:
                self.training_data_cell_layer = None
            if event.value == self.training_data_non_cell_layer:
                self.training_data_non_cell_layer = None

    @staticmethod
    def _update_combobox_options(combobox: QComboBox, options_list: List[str]):
        original_text = combobox.currentText()
        combobox.clear()
        combobox.addItems(options_list)
        combobox.setCurrentText(original_text)

    def _get_layer_names(
        self,
        layer_type: napari.layers.Layer = napari.layers.Image,
        default: str = "",
    ) -> List[str]:
        """
        Get list of layer names of a given layer type.
        """
        layer_names = [
            layer.name
            for layer in self.viewer.layers
            if isinstance(layer, layer_type)
        ]

        if layer_names:
            return [default] + layer_names
        else:
            return [default]

    def setup_main_layout(self):
        """
        Construct main layout of widget.
        """
        self.layout = QGridLayout()
        self.layout.setContentsMargins(10, 10, 10, 10)
        self.layout.setAlignment(QtCore.Qt.AlignTop)
        self.layout.setSpacing(4)

        self.add_loading_panel(1)

        self.status_label = QLabel()
        row, col = 7, 0
        self.layout.addWidget(self.status_label, row, col)
        self.update_status_label("Ready")

        self.progress_bar = ProgressBar()
        row, col = 8, 0
        self.layout.addWidget(self.progress_bar.native, row, col)

        self.setLayout(self.layout)

    def _set_voxel_size(self, value: float, index: int) -> None:
        self.voxel_sizes[index] = value

    def _set_normalization_n_sampling_planes(self, value: int) -> None:
        self.normalization_n_sampling_planes = value

    def add_loading_panel(self, row: int, column: int = 0):
        self.load_data_panel = QGroupBox("Load data")
        self.load_data_layout = QGridLayout()
        self.load_data_layout.setSpacing(15)
        self.load_data_layout.setContentsMargins(10, 10, 10, 10)
        self.load_data_layout.setAlignment(QtCore.Qt.AlignBottom)

        self.signal_image_choice, _ = add_combobox(
            self.load_data_layout,
            "Signal image",
            self.image_layer_names,
            1,
            callback=self.set_signal_image,
        )
        self.background_image_choice, _ = add_combobox(
            self.load_data_layout,
            "Background image",
            self.image_layer_names,
            2,
            callback=self.set_background_image,
        )
        box_z = add_float_box(
            self.load_data_layout,
            self.voxel_sizes[0],
            0,
            1000,
            "Voxel size (z)",
            0.01,
            tooltip="Size of your voxels in the axial dimension (microns)",
            row=3,
        )
        box_z.valueChanged.connect(partial(self._set_voxel_size, index=0))
        box_y = add_float_box(
            self.load_data_layout,
            self.voxel_sizes[1],
            0,
            1000,
            "Voxel size (y)",
            0.01,
            tooltip="Size of your voxels in the y direction "
            "(top to bottom) (microns)",
            row=4,
        )
        box_y.valueChanged.connect(partial(self._set_voxel_size, index=1))
        box_x = add_float_box(
            self.load_data_layout,
            self.voxel_sizes[2],
            0,
            1000,
            "Voxel size (x)",
            0.01,
            tooltip="Size of your voxels in the x direction "
            "(left to right) (microns)",
            row=5,
        )
        box_x.valueChanged.connect(partial(self._set_voxel_size, index=2))
        self.voxel_sizes_boxes = box_z, box_y, box_x

        box_norm = add_int_box(
            self.load_data_layout,
            self.normalization_n_sampling_planes,
            1,
            10000,
            "Normalization sampling planes",
            6,
            tooltip="Number of z-planes, equally spaced in the z-axis, used to"
            " estimate the mean and std of the dataset. Used to normalize the "
            "extracted cubes during training, if enabled there.",
        )
        box_norm.valueChanged.connect(
            self._set_normalization_n_sampling_planes
        )
        self.norm_sampling_box = box_norm
        self.training_data_cell_choice, self.training_data_cell_label = (
            add_combobox(
                self.load_data_layout,
                "Training data (cells, 0)",
                self.point_layer_names,
                7,
                callback=self.set_training_data_cell,
            )
        )
        self._cell_label_update()
        (
            self.training_data_non_cell_choice,
            self.training_data_non_cell_label,
        ) = add_combobox(
            self.load_data_layout,
            "Training data (non-cells, 0)",
            self.point_layer_names,
            row=8,
            callback=self.set_training_data_non_cell,
        )
        self._non_cell_label_update()
        self.mark_as_cell_button = add_button(
            "Mark as cell(s)",
            self.load_data_layout,
            self.mark_as_cell,
            row=9,
            tooltip="Mark all selected points as non cell. Shortcut: 'c'",
        )
        self.mark_as_non_cell_button = add_button(
            "Mark as non cell(s)",
            self.load_data_layout,
            self.mark_as_non_cell,
            row=9,
            column=1,
            tooltip="Mark all selected points as non cell. Shortcut: 'x'",
        )
        self.add_training_data_button = add_button(
            "Add training data layers",
            self.load_data_layout,
            self.add_training_data,
            row=10,
        )
        self.save_training_data_button = add_button(
            "Save training data",
            self.load_data_layout,
            self.save_training_data,
            row=10,
            column=1,
        )
        self.load_data_layout.setColumnMinimumWidth(0, COLUMN_WIDTH)
        self.load_data_panel.setLayout(self.load_data_layout)
        self.load_data_panel.setVisible(True)
        self.layout.addWidget(self.load_data_panel, row, column, 1, 1)

    def setup_keybindings(self):
        self.viewer.bind_key("c", self.mark_as_cell, overwrite=True)
        self.viewer.bind_key("x", self.mark_as_non_cell, overwrite=True)

    def set_signal_image(self):
        """
        Set signal layer from current signal text box selection.
        """
        if self.signal_image_choice.currentText() != "":
            self.signal_layer = self.viewer.layers[
                self.signal_image_choice.currentText()
            ]
        else:
            self.signal_layer = None

    def set_background_image(self):
        """
        Set background layer from current background text box selection.
        """
        if self.background_image_choice.currentText() != "":
            self.background_layer = self.viewer.layers[
                self.background_image_choice.currentText()
            ]
        else:
            self.background_layer = None

    def _cell_label_update(self, *args, **kwargs) -> None:
        layer = self.training_data_cell_layer
        label = self.training_data_cell_label

        count = "empty"
        if layer and len(layer.data):
            count = len(layer.data)
        label.setText(f"Training data (cells, {count})")

    def _non_cell_label_update(self, *args, **kwargs) -> None:
        layer = self.training_data_non_cell_layer
        label = self.training_data_non_cell_label

        count = "empty"
        if layer and len(layer.data):
            count = len(layer.data)
        label.setText(f"Training data (non-cells, {count})")

    def set_training_data_cell(self):
        """
        Set cell training data from current training data text box selection.
        """
        old_layer = self.training_data_cell_layer
        if old_layer is not None:
            old_layer.events.data.disconnect(self._cell_label_update)

        name = self.training_data_cell_choice.currentText()
        if name:
            layer = self.viewer.layers[name]
            self.training_data_cell_layer = layer
            layer.metadata["point_type"] = Cell.CELL
            layer.metadata["training_data"] = True

            layer.events.data.connect(self._cell_label_update)
        else:
            self.training_data_cell_layer = None

        self._cell_label_update()

    def set_training_data_non_cell(self):
        """
        Set non-cell training data from current training data text box
        selection.
        """
        old_layer = self.training_data_non_cell_layer
        if old_layer is not None:
            old_layer.events.data.disconnect(self._non_cell_label_update)

        name = self.training_data_non_cell_choice.currentText()
        if name:
            layer = self.viewer.layers[name]
            self.training_data_non_cell_layer = layer
            layer.metadata["point_type"] = Cell.UNKNOWN
            layer.metadata["training_data"] = True

            layer.events.data.connect(self._non_cell_label_update)
        else:
            self.training_data_non_cell_layer = None

        self._non_cell_label_update()

    def add_training_data(self):
        cell_name = "Training data (cells)"
        non_cell_name = "Training data (non cells)"

        overwrite = False
        if self.training_data_cell_layer or self.training_data_non_cell_layer:
            overwrite = display_warning(
                self,
                "Training data layers exist",
                "Training data layers already exist,  "
                "overwrite with empty layers?.",
            )
        else:
            if self.training_data_cell_layer:
                self.training_data_cell_layer.remove()
            self._add_training_data_layers(cell_name, non_cell_name)

        if overwrite:
            if self.training_data_cell_layer:
                self.viewer.layers.remove(self.training_data_cell_layer.name)
            if self.training_data_non_cell_layer:
                self.viewer.layers.remove(
                    self.training_data_non_cell_layer.name
                )

            self._add_training_data_layers(cell_name, non_cell_name)

    def _add_training_data_layers(self, cell_name: str, non_cell_name: str):
        self.training_data_cell_layer = self.viewer.add_points(
            None,
            ndim=3,
            symbol="ring",
            n_dimensional=True,
            size=15,
            opacity=0.6,
            face_color="lightgoldenrodyellow",
            name=cell_name,
            metadata=dict(point_type=Cell.CELL, training_data=True),
        )
        self.training_data_cell_choice.setCurrentText(
            self.training_data_cell_layer.name
        )

        self.training_data_non_cell_layer = self.viewer.add_points(
            None,
            ndim=3,
            symbol="ring",
            n_dimensional=True,
            size=15,
            opacity=0.6,
            face_color="lightskyblue",
            name=non_cell_name,
            metadata=dict(point_type=Cell.UNKNOWN, training_data=True),
        )
        self.training_data_non_cell_choice.setCurrentText(
            self.training_data_non_cell_layer.name
        )

    def mark_as_cell(self, viewer=None):
        self.mark_point_as_type("cell")

    def mark_as_non_cell(self, viewer=None):
        self.mark_point_as_type("non-cell")

    def mark_point_as_type(self, point_type: str):
        if not (
            self.training_data_cell_layer and self.training_data_non_cell_layer
        ):
            show_info(
                "No training data layers have been chosen. "
                "Please add training data layers. ",
            )
            return

        if len(self.viewer.layers.selection) == 1:
            layer = list(self.viewer.layers.selection)[0]
            if isinstance(layer, napari.layers.Points):
                if len(layer.data) > 0:
                    if point_type == "cell":
                        destination_layer = self.training_data_cell_layer
                    else:
                        destination_layer = self.training_data_non_cell_layer
                    show_info(
                        f"Adding {len(layer.selected_data)} "
                        f"points to layer: {destination_layer.name}"
                    )

                    selected_points = layer.data[list(layer.selected_data)]
                    destination_layer.data = np.vstack(
                        (destination_layer.data, selected_points)
                    )

                else:
                    show_info(
                        "No points are selected in the current layer. "
                        "Please select some points.",
                    )

            else:
                show_info(
                    "This is not a points layer. "
                    "Please choose a points layer, and select some points.",
                )
        elif len(self.viewer.layers.selected) == 0:
            show_info(
                "No layers are selected. "
                "Please choose a single points layer, and select some points.",
            )
        else:
            show_info(
                "More than one layer is selected. "
                "Please choose a single points layer, and select some points.",
            )

    def save_training_data(
        self,
        *,
        block: bool = False,
        prompt_for_directory: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        block :
            If `True` block execution until all cubes are saved.
        prompt_for_directory :
            If `True` show a file dialog for the user to select a directory.
        """

        if self.is_data_extractable():
            if prompt_for_directory:
                self.get_output_directory()
                # if the directory is not empty
                if any(self.output_directory.iterdir()):
                    choice = display_warning(
                        self,
                        "About to save training data",
                        "Existing files will be will be deleted. Proceed?",
                    )
                    if not choice:
                        return
            if self.output_directory is not None:
                self._prep_directories_for_save()
                self._extract_cubes(block=block)
                if block:
                    self._finish_save()

    def _prep_directories_for_save(self):
        self.yaml_filename = self.output_directory / "training.yaml"
        self.cell_cube_dir = self.output_directory / "cells"
        self.no_cell_cube_dir = self.output_directory / "non_cells"

        self._delete_existing_saved_training_data()

    def _delete_existing_saved_training_data(self):
        self.yaml_filename.unlink(missing_ok=True)
        for directory in (
            self.cell_cube_dir,
            self.no_cell_cube_dir,
        ):
            if directory.exists():
                delete_directory_contents(directory)
            else:
                directory.mkdir(exist_ok=True, parents=True)

    def _extract_cubes(self, *, block=False):
        """
        Parameters
        ----------
        block :
            If `True` block execution until all cubes are saved.
        """
        self.update_status_label("Extracting cubes")
        self.convert_layers_to_cells()

        if block:
            cubes = self.extract_cubes()
            while True:
                try:
                    next(cubes)
                except StopIteration:
                    break
        else:

            @thread_worker(
                connect={
                    "yielded": self.update_progress,
                    "returned": lambda _: self._finish_save(),
                }
            )
            def extract_cubes():
                yield from self.extract_cubes()

            extract_cubes()

    def _finish_save(self):
        self._save_yaml_file()
        show_info("Done")
        self.update_status_label("Ready")

    @property
    def has_background(self) -> bool:
        return self.background_layer is not None

    @property
    def background_data(self):
        return self.background_layer.data if self.has_background else None

    def is_data_extractable(self) -> bool:
        if (
            self.check_training_data_exists()
            and self.check_image_data_for_extraction()
        ):
            return True
        else:
            return False

    def check_image_data_for_extraction(self) -> bool:
        if not self.signal_layer:
            show_info(
                "Please ensure a signal image is loaded into napari, and "
                "selected in the sidebar. ",
            )
            return False

        if self.has_background and (
            self.signal_layer.data.shape != self.background_layer.data.shape
        ):
            show_info(
                "Please ensure both signal and background images are the "
                "same size and shape.",
            )
            return False

        return True

    def check_training_data_exists(self) -> bool:
        """
        Checks that
        - both training data layers exists
        - at least one of them is not empty.

        Will display a popup dialog and return False if these conditions
        are not both fulfilled.

        Will show a notification if only one layer is non-empty, but this
        is considered valid.

        Returns
        -------
        bool
            True if both training layers exists and at least one
            of them contains some data. False otherwise.
        """
        both_training_layers_exist = (
            self.training_data_cell_layer and self.training_data_non_cell_layer
        )

        if not both_training_layers_exist:
            display_info(
                self,
                "No training data layers have been added.",
                "Please add layers for both cells and non-cells,"
                "and annotate some points.",
            )
            return False

        at_least_one_training_layer_contains_data = (
            len(self.training_data_cell_layer.data) > 0
            or len(self.training_data_non_cell_layer.data) > 0
        )

        both_training_layers_contain_data = (
            len(self.training_data_cell_layer.data) > 0
            and len(self.training_data_non_cell_layer.data) > 0
        )

        if at_least_one_training_layer_contains_data:
            if not both_training_layers_contain_data:
                show_info(
                    "One of the training layers is empty. This is OK, but"
                    "For optimal (re-)training ensure you have roughly equal "
                    "number of points in each of your training points layers."
                )
            return True
        else:
            display_info(
                self,
                "No training data points have been added.",
                "Please annotate points in the training data layers.",
            )
            return False

    def get_output_directory(self):
        """
        Shows file dialog to choose output directory
        """
        self.update_status_label("Setting output directory...")
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        self.output_directory = QFileDialog.getExistingDirectory(
            self,
            "Select output directory",
            options=options,
        )
        if self.output_directory != "":
            self.output_directory = Path(self.output_directory)
        else:
            self.output_directory = None

    def convert_layers_to_cells(self):
        self.cells_to_extract = convert_layer_to_cells(
            self.training_data_cell_layer.data
        )
        self.non_cells_to_extract = convert_layer_to_cells(
            self.training_data_non_cell_layer.data, cells=False
        )

        self.cells_to_extract = list(set(self.cells_to_extract))
        self.non_cells_to_extract = list(set(self.non_cells_to_extract))

    def _calculate_channel_stats(self):
        self.update_status_label("Estimating signal mean/std...")
        signal_stat = dataset_mean_std(
            self.signal_layer.data, self.normalization_n_sampling_planes
        )
        if not self.has_background:
            return signal_stat, None
        self.update_status_label("Estimating background mean/std...")
        bg_stat = dataset_mean_std(
            self.background_layer.data, self.normalization_n_sampling_planes
        )
        return signal_stat, bg_stat

    def _save_yaml_file(self):
        signal_stat, bg_stat = self._calculate_channel_stats()
        bg_channel = 1 if self.has_background else NO_BACKGROUND_CHANNEL

        cells_dir = self.cell_cube_dir.relative_to(self.yaml_filename.parent)
        non_cells_dir = self.no_cell_cube_dir.relative_to(
            self.yaml_filename.parent
        )

        # napari includes the filename if the image layer came from a file
        sig_source = ""
        if self.signal_layer.source and self.signal_layer.source.path:
            sig_source = str(Path(self.signal_layer.source.path.resolve()))
        bg_source = ""
        if (
            self.has_background
            and self.background_layer.source
            and self.background_layer.source.path
        ):
            bg_source = str(Path(self.background_layer.source.path.resolve()))

        def cube_section(cube_dir, cube_type):
            section = {
                "cube_dir": str(cube_dir),
                "cell_def": "",
                "type": cube_type,
                "signal_channel": 0,
                "bg_channel": bg_channel,
                "signal_mean": signal_stat[0],
                "signal_std": signal_stat[1],
                "signal_source": sig_source,
                "background_source": bg_source,
            }
            if bg_stat is not None:
                section["bg_mean"] = bg_stat[0]
                section["bg_std"] = bg_stat[1]
            return section

        yaml_section = [
            cube_section(cells_dir, "cell"),
            cube_section(non_cells_dir, "no_cell"),
        ]

        yaml_contents = {"data": yaml_section}
        save_yaml(yaml_contents, self.yaml_filename)

    def update_progress(self, attributes: dict):
        """
        Update progress bar with ``attributes``.
        """
        for attr in attributes:
            self.progress_bar.__setattr__(attr, attributes[attr])

    def update_status_label(self, label: str):
        self.status_label.setText(label)

    def extract_cubes(self):
        """
        Yields
        ------
        dict
            Attributes used to update a progress bar. The keys can be any of
            the properties of `magicgui.widgets.ProgressBar`.
        """

        to_extract = {
            "cells": self.cells_to_extract,
            "non_cells": self.non_cells_to_extract,
        }

        directories = {
            "cells": self.cell_cube_dir,
            "non_cells": self.no_cell_cube_dir,
        }

        background_array = self.background_data

        for cell_type in ["cells", "non_cells"]:
            cell_type_output_directory = directories[cell_type]
            cell_list = to_extract[cell_type]

            self.update_status_label(f"Saving {cell_type}...")

            cube_generator = CuboidArrayDataset(
                signal_array=self.signal_layer.data,
                background_array=background_array,
                points=cell_list,
                data_voxel_sizes=self.voxel_sizes,
                network_voxel_sizes=self.network_voxel_sizes,
                network_cuboid_voxels=(
                    self.cube_depth,
                    self.cube_height,
                    self.cube_width,
                ),
                axis_order=("z", "y", "x"),
                output_axis_order=("z", "y", "x", "c"),
                max_axis_0_cuboids_buffered=1,
                target_output="index",
            )
            # use sampler and data loader so we can use the z sorting for
            # better caching. Potentially also for multiple workers.
            sampler = CuboidBatchSampler(
                dataset=cube_generator,
                batch_size=1,
                sort_by_axis="z",
            )
            # Set up progress bar
            yield {
                "value": 0,
                "min": 0,
                "max": len(sampler),
            }

            i = 0
            for batch in sampler:
                # manually sample the dataset using the sampler so it's sampled
                # ordered by z, for efficiency
                images, points_index = cube_generator[batch]
                for image, point_index in zip(images, points_index):
                    image = image.numpy()
                    # the  output is the index of the input points
                    cell = cell_list[int(point_index.item())]
                    for channel in range(image.shape[-1]):
                        save_cube(
                            image,
                            cell.to_dict(),
                            channel,
                            cell_type_output_directory,
                        )

                    # Update progress bar
                    yield {"value": i + 1}
                    i += 1

            self.update_status_label("Finished saving cubes")


def save_cube(
    array: np.ndarray, point_info: dict, channel: int, output_directory: Path
):
    filename = (
        f"pCellz{point_info['z']}y{point_info['y']}"
        f"x{point_info['x']}Ch{channel}.tif"
    )
    tifffile.imwrite(output_directory / filename, array[:, :, :, channel])
