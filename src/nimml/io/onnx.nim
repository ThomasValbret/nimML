## ONNX — sous-ensemble qualifié (protobuf + import ; export/validation lots suivants).
## Voir docs/ONNX.md (PR validation) et internal/onnx/design.md.
import ./onnx/[error, protobuf, proto_types, ops_support, import_model]
export error, protobuf, proto_types, ops_support, import_model
