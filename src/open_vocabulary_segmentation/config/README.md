# config

## Overview

Ready-made YAML presets of every supported model, named by model variant and size. Each preset's section maps
one-to-one onto the fields of a settings dataclass (enums written by value, nested dataclasses as nested sections,
`null` for absent values), so it can be built with any dataclass builder such as
`DictConfigHandler.build_dataclass(SegmenterSettings, key="segmenter")` and loaded by the loader of the settings. How a
model runs is its `execution` section, the `RuntimeSettings` of `inference_engine`; trackers read one frame at a time,
so theirs leaves out `batch_size`.

| Folder | Section | Settings | Presets |
| ------ | ------- | -------- | ------- |
| [sam/](./sam) | `segmenter` | `SegmenterSettings` | SAM `vit_base`, `vit_large`, `vit_huge` + Grounding DINO tiny |
| [sam2/](./sam2) | `segmenter` | `SegmenterSettings` | SAM 2.1 `hiera_tiny`, `hiera_small`, `hiera_base_plus`, `hiera_large` + Grounding DINO tiny |
| [sam3/](./sam3) | `segmenter` | `SegmenterSettings` | SAM 3 `original` and SAM 3.1 `v3_1` (gated weights, SAM 3.1 as a pickle); SAM 3-LiteText `litetext_s0`, `litetext_s1`, `litetext_l` (light MobileCLIP-style text encoders) |
| [edgetam/](./edgetam) | `segmenter` | `SegmenterSettings` | EdgeTAM `original` + Grounding DINO tiny |
| [florence2/](./florence2) | `segmenter` | `SegmenterSettings` | `base`, `base_ft`, `large`, `large_ft` |
| [florence2_referring/](./florence2_referring) | `segmenter` | `SegmenterSettings` | `base`, `base_ft`, `large`, `large_ft` |
| [promptable/](./promptable) | `promptable_segmenter` | `PromptableSegmenterSettings` | `sam/`, `sam2/`, `sam3/`, `edgetam/`, `florence2/` variants |
| [tracker/](./tracker) | `object_tracker` | `ObjectTrackerSettings` | `sam2/` SAM 2.1 variants, `sam3/original`, `sam3/v3_1`, `edgetam/original` |
| [concept_tracker/](./concept_tracker) | `concept_tracker` | `ConceptTrackerSettings` | `sam3/original` |
| [mask_generation/](./mask_generation) | `mask_generator` | `MaskGeneratorSettings` | `sam/`, `sam2/`, `sam3/`, `edgetam/` variants with SAM's (SAM) or SAM 2's (SAM 2, SAM 3, EdgeTAM) defaults |

Box-prompted presets (`sam`, `sam2`, `edgetam`) carry a `box_detector` section in the format of
`open_vocabulary_detector.DetectorSettings`, using Grounding DINO tiny; replace it with any detector preset of that
package. Every preset runs in `float32`; on a GPU, `bfloat16` is the precision SAM 2 and SAM 3 were trained in.
Every preset loads the checkpoint with PyTorch; to serve a SAM-family, SAM 3, video tracker or concept tracker
checkpoint with ONNX Runtime or Triton, export it (box-prompted segmenters export their promptable segmenter), then set
`execution.runtime` and point `weights.name` at the export directory.
A checkpoint the package declares is named without its Hub owner and is pinned and verified; `license`, `revision` and
`is_pickle_allowed` are for others.
SAM 3.1 has no concept tracker preset, since only its object tracker is supported.
A preset is a starting point to copy into an application config.

## Examples

```yaml
promptable_segmenter:
  backend: sam2
  weights:
    name: sam2.1-hiera-tiny
    license: null
    revision: null
    is_pickle_allowed: false
  decode_batch_size: 64
  execution:
    device: auto
    precision: float32
    batch_size: 4
    runtime: pytorch
    onnx_runtime:
      accelerator: auto
      tensorrt:
        is_fp16_enabled: false
        is_bf16_enabled: false
        engine_cache_directory: null
        timing_cache_directory: null
        max_workspace_bytes: null
        builder_optimization_level: 3
      cuda:
        memory_limit_bytes: null
        arena_extend_strategy: next_power_of_two
        convolution_algorithm_search: exhaustive
        is_tf32_enabled: true
      coreml:
        compute_units: all
        model_format: ml_program
        specialization_strategy: default
        is_low_precision_gpu_accumulation_allowed: false
        model_cache_directory: null
        fixed_batch_size: null
    triton_url: localhost:8000
    triton_protocol: http
```

```python
settings = DictConfigHandler(cfg=OmegaConf.load(path)).build_dataclass(ObjectTrackerSettings, key="object_tracker")
tracker = ObjectTrackerLoader.load(settings)
```
