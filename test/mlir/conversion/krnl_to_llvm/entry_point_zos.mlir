// RUN: onnx-mlir-opt --convert-krnl-to-llvm --canonicalize %s -split-input-file | FileCheck %s

// COM: On z/OS, the entry point name and the signatures are EBCDIC unless the
// COM: module attribute "onnx-mlir.zos-char-mode" (set by onnx-mlir
// COM: --zos-char-mode) is "ascii".

// COM: No char mode attribute: EBCDIC.
module attributes {llvm.target_triple = "s390x-ibm-zos"} {
  func.func private @first_entry(%arg0: memref<10xf32>) -> memref<10xf32> {
    return %arg0 : memref<10xf32>
  }
  "krnl.entry_point"() {func = @first_entry, numInputs = 1 : i32, numOutputs = 1 : i32, signature = "[in_sig]\00@[out_sig]\00"} : () -> ()

// CHECK-LABEL: module attributes {llvm.target_triple = "s390x-ibm-zos"}
// CHECK:         llvm.mlir.global external constant @_entry_point_0("\99\A4\95m\94\81\89\95m\87\99\81\97\88\00")
// CHECK:         llvm.mlir.global external constant @_entry_point_0_in_sig("\AD\89\95m\A2\89\87\BD\00")
// CHECK:         llvm.mlir.global external constant @_entry_point_0_out_sig("\AD\96\A4\A3m\A2\89\87\BD\00")
// CHECK:         llvm.func @run_main_graph
}

// -----

// COM: --zos-char-mode=ebcdic: EBCDIC.
module attributes {llvm.target_triple = "s390x-ibm-zos", "onnx-mlir.zos-char-mode" = "ebcdic"} {
  func.func private @first_entry(%arg0: memref<10xf32>) -> memref<10xf32> {
    return %arg0 : memref<10xf32>
  }
  "krnl.entry_point"() {func = @first_entry, numInputs = 1 : i32, numOutputs = 1 : i32, signature = "[in_sig]\00@[out_sig]\00"} : () -> ()

// CHECK-LABEL: "onnx-mlir.zos-char-mode" = "ebcdic"
// CHECK:         llvm.mlir.global external constant @_entry_point_0("\99\A4\95m\94\81\89\95m\87\99\81\97\88\00")
// CHECK:         llvm.mlir.global external constant @_entry_point_0_in_sig("\AD\89\95m\A2\89\87\BD\00")
// CHECK:         llvm.mlir.global external constant @_entry_point_0_out_sig("\AD\96\A4\A3m\A2\89\87\BD\00")
// CHECK:         llvm.func @run_main_graph
}

// -----

// COM: --zos-char-mode=ascii: ASCII, as for other targets.
module attributes {llvm.target_triple = "s390x-ibm-zos", "onnx-mlir.zos-char-mode" = "ascii"} {
  func.func private @first_entry(%arg0: memref<10xf32>) -> memref<10xf32> {
    return %arg0 : memref<10xf32>
  }
  "krnl.entry_point"() {func = @first_entry, numInputs = 1 : i32, numOutputs = 1 : i32, signature = "[in_sig]\00@[out_sig]\00"} : () -> ()

// CHECK-LABEL: "onnx-mlir.zos-char-mode" = "ascii"
// CHECK:         llvm.mlir.global external constant @_entry_point_0("run_main_graph\00")
// CHECK:         llvm.mlir.global external constant @_entry_point_0_in_sig("[in_sig]\00")
// CHECK:         llvm.mlir.global external constant @_entry_point_0_out_sig("[out_sig]\00")
// CHECK:         llvm.func @run_main_graph
}
