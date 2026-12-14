from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import List, Optional

import numpy
import torch
from brainglobe_utils.cells.cells import Cell

from cellfinder.napari.input_container import InputContainer
from cellfinder.napari.utils import html_label_widget


@dataclass
class DataInputs(InputContainer):
    """Container for image-related ("Data") inputs."""

    signal_array: numpy.ndarray = None
    background_array: Optional[numpy.ndarray] = None
    voxel_size_z: float = 5
    voxel_size_y: float = 2
    voxel_size_x: float = 2
    dimensions: int = 3

    def as_core_arguments(self) -> dict:
        """
        Passes voxel size data as one tuple instead of 3 individual floats
        """
        data_input_dict = super().as_core_arguments()
        data_input_dict["voxel_sizes"] = (
            self.voxel_size_z,
            self.voxel_size_y,
            self.voxel_size_x,
        )
        # del operator doesn't affect self, because asdict creates a copy of
        # the dict.
        del data_input_dict["voxel_size_z"]
        del data_input_dict["voxel_size_y"]
        del data_input_dict["voxel_size_x"]
        return data_input_dict

    @property
    def nplanes(self):
        if self.signal_array.ndim == 2:
            return 1
        return len(self.signal_array)

    @classmethod
    def widget_representation(cls) -> dict:
        return dict(
            data_options=html_label_widget("Data:"),
            voxel_size_z=cls._custom_widget(
                "voxel_size_z", custom_label="Voxel size (z)"
            ),
            voxel_size_y=cls._custom_widget(
                "voxel_size_y", custom_label="Voxel size (y)"
            ),
            voxel_size_x=cls._custom_widget(
                "voxel_size_x", custom_label="Voxel size (x)"
            ),
            dimensions=cls._dimensions_widget(),
        )


@dataclass
class DetectionInputs(InputContainer):
    """Container for cell candidate detection inputs."""

    skip_detection: bool = False
    detected_cells: Optional[List[Cell]] = None
    soma_diameter: float = 16.0
    ball_xy_size: float = 6
    ball_z_size: float = 15
    ball_overlap_fraction: float = 0.6
    log_sigma_size: float = 0.2
    n_sds_above_mean_thresh: float = 10
    n_sds_above_mean_tiled_thresh: float = 10
    tiled_thresh_tile_size: float = 0
    soma_spread_factor: float = 1.4
    max_cluster_size: float = 100000
    detection_batch_size: int = 1
    detect_centre_of_intensity: bool = False

    def as_core_arguments(self) -> dict:
        return super().as_core_arguments()

    @classmethod
    def widget_representation(cls) -> dict:
        return dict(
            detection_options=html_label_widget("Detection:"),
            skip_detection=dict(value=cls.defaults()["skip_detection"]),
            soma_diameter=cls._custom_widget("soma_diameter"),
            ball_xy_size=cls._custom_widget(
                "ball_xy_size", custom_label="Ball filter (xy)"
            ),
            ball_z_size=cls._custom_widget(
                "ball_z_size", custom_label="Ball filter (z)"
            ),
            ball_overlap_fraction=cls._custom_widget(
                "ball_overlap_fraction", custom_label="Ball overlap"
            ),
            log_sigma_size=cls._custom_widget(
                "log_sigma_size", custom_label="Filter width"
            ),
            n_sds_above_mean_thresh=cls._custom_widget(
                "n_sds_above_mean_thresh", custom_label="Plane threshold"
            ),
            n_sds_above_mean_tiled_thresh=cls._custom_widget(
                "n_sds_above_mean_tiled_thresh", custom_label="Tiled threshold"
            ),
            tiled_thresh_tile_size=cls._custom_widget(
                "tiled_thresh_tile_size",
                custom_label="Thresholding tile size",
            ),
            detect_centre_of_intensity=cls._custom_widget(
                "detect_centre_of_intensity",
                custom_label="Use centre of intensity",
            ),
            soma_spread_factor=cls._custom_widget(
                "soma_spread_factor", custom_label="Split cell spread"
            ),
            max_cluster_size=cls._custom_widget(
                "max_cluster_size",
                custom_label="Split max cluster",
                min=0,
                max=10000000,
            ),
            detection_batch_size=cls._custom_widget(
                "detection_batch_size", custom_label="Batch size (detection)"
            ),
        )


class ModelSource(Enum):
    PRETRAINED = auto()
    CUSTOM = auto()
    SKIP = auto()

    @classmethod
    def from_options(
        cls, skip_classification: bool, use_pre_trained_weights: bool
    ) -> "ModelSource":
        if skip_classification:
            return cls.SKIP
        return cls.PRETRAINED if use_pre_trained_weights else cls.CUSTOM


@dataclass
class ClassificationInputs(InputContainer):
    """Container for classification inputs."""

    skip_classification: bool = False
    use_pre_trained_weights: bool = True
    trained_model: Optional[Path] = None
    classification_batch_size: int = 64
    normalize_channels: bool = False
    normalization_n_sampling_planes: int = 50

    @property
    def model_source(self) -> ModelSource:
        return ModelSource.from_options(
            self.skip_classification, self.use_pre_trained_weights
        )

    def as_core_arguments(self) -> dict:
        args = super().as_core_arguments()
        del args["use_pre_trained_weights"]
        if self.model_source is not ModelSource.CUSTOM:
            args["trained_model"] = None
        return args

    @classmethod
    def widget_representation(cls) -> dict:
        return dict(
            classification_options=html_label_widget("Classification:"),
            skip_classification=dict(
                value=cls.defaults()["skip_classification"]
            ),
            use_pre_trained_weights=dict(
                value=cls.defaults()["use_pre_trained_weights"]
            ),
            trained_model=dict(value=cls.defaults()["trained_model"]),
            classification_batch_size=dict(
                value=cls.defaults()["classification_batch_size"],
                label="Batch size (classification)",
            ),
            normalize_channels=dict(
                value=cls.defaults()["normalize_channels"],
                label="Normalize data",
            ),
            normalization_n_sampling_planes=dict(
                value=cls.defaults()["normalization_n_sampling_planes"],
                label="Normalization sampling planes",
            ),
        )


@dataclass
class MiscInputs(InputContainer):
    """Container for miscellaneous inputs."""

    start_plane: int = 0
    end_plane: int = 0
    n_free_cpus: int = 2
    analyse_local: bool = False
    use_gpu: bool = field(default_factory=lambda: torch.cuda.is_available())
    pin_memory: bool = False
    debug: bool = False

    def as_core_arguments(self) -> dict:
        misc_input_dict = super().as_core_arguments()
        misc_input_dict["torch_device"] = "cuda" if self.use_gpu else "cpu"
        del misc_input_dict["use_gpu"]
        del misc_input_dict["debug"]
        del misc_input_dict["analyse_local"]
        return misc_input_dict

    @classmethod
    def widget_representation(cls) -> dict:
        return dict(
            misc_options=html_label_widget("Miscellaneous:"),
            start_plane=cls._custom_widget("start_plane", min=0, max=100000),
            end_plane=cls._custom_widget("end_plane", min=0, max=100000),
            n_free_cpus=cls._custom_widget(
                "n_free_cpus", custom_label="Number of free CPUs"
            ),
            analyse_local=dict(value=cls.defaults()["analyse_local"]),
            use_gpu=dict(
                widget_type="CheckBox",
                label="Use GPU",
                value=cls.defaults()["use_gpu"],
                enabled=torch.cuda.is_available(),
            ),
            pin_memory=dict(
                widget_type="CheckBox",
                label="Pin data to memory",
                value=cls.defaults()["pin_memory"],
            ),
            debug=dict(value=cls.defaults()["debug"]),
        )
