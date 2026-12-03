"""RGB-D depth, simulator geometry, and shot-local video utilities."""

from .artifacts import (
    ArtifactMetadata,
    LoadedArtifact,
    load_tensor_artifact,
    sha256_file,
    write_tensor_artifact,
)
from .config import (
    load_config,
)
from .contracts import (
    TEMPORAL_DEPTH_SCHEMA_VERSION,
    CorrespondenceFrame,
    DepthFrame,
    FrameKey,
    ProviderIdentity,
    StabilizedDepthFrame,
)
from .correspondence import (
    CorrespondenceValidationConfig,
    CorrespondenceValidationResult,
    forward_backward_cycle_error,
    resize_flow,
    sample_with_flow,
    validate_bidirectional_correspondence,
)
from .dataset import (
    TemporalWindowDataset,
    TemporalWindowDatasetConfig,
    load_rgb_frame,
)
from .manifest import (
    TRAINING_MANIFEST_SCHEMA_VERSION,
    SequenceManifestEntry,
    TrainingManifest,
    discover_prepared_sequence,
    load_training_manifest,
    load_training_manifest_snapshot,
    save_training_manifest,
)
from .preprocessing import (
    CORPUS_INDEX_SCHEMA_VERSION,
    MetricDepthProvider,
    normalize_single_depth_map,
    precompute_depth_sequence,
)
from .shots import (
    HardCutDecision,
    HardCutDetector,
    HardCutDetectorConfig,
    detect_hard_cut_boundaries,
)

__all__ = [
    "ArtifactMetadata",
    "CORPUS_INDEX_SCHEMA_VERSION",
    "CorrespondenceFrame",
    "CorrespondenceValidationConfig",
    "CorrespondenceValidationResult",
    "DepthFrame",
    "FrameKey",
    "HardCutDecision",
    "HardCutDetector",
    "HardCutDetectorConfig",
    "LoadedArtifact",
    "MetricDepthProvider",
    "ProviderIdentity",
    "SequenceManifestEntry",
    "StabilizedDepthFrame",
    "TEMPORAL_DEPTH_SCHEMA_VERSION",
    "TRAINING_MANIFEST_SCHEMA_VERSION",
    "TemporalWindowDataset",
    "TemporalWindowDatasetConfig",
    "TrainingManifest",
    "detect_hard_cut_boundaries",
    "discover_prepared_sequence",
    "forward_backward_cycle_error",
    "load_config",
    "load_rgb_frame",
    "load_tensor_artifact",
    "load_training_manifest",
    "load_training_manifest_snapshot",
    "normalize_single_depth_map",
    "precompute_depth_sequence",
    "resize_flow",
    "sample_with_flow",
    "save_training_manifest",
    "sha256_file",
    "validate_bidirectional_correspondence",
    "write_tensor_artifact",
]
