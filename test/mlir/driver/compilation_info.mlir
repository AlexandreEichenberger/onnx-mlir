// RUN: onnx-mlir --EmitLLVMIR --printIR %if system-zos %{--zos-char-mode=ebcdic%} %s | FileCheck %s --check-prefix=%if system-zos %{ZOS%} %else %{CHECK%}

// On a z/OS host the default target is z/OS. With --zos-char-mode=ebcdic, the
// compilation info JSON string is emitted in EBCDIC ("{" is \C0).

module {
  func.func @main_graph(%arg0: tensor<?x?x?xf32>) -> tensor<?x?x?xf32> {
    %0 = "onnx.Relu"(%arg0) : (tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    onnx.Return %0 : tensor<?x?x?xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()
}

// CHECK:         llvm.mlir.global internal constant @om_compilation_info_json_compilation_info(
// CHECK-SAME:      \22compiler_version\22:
// CHECK-SAME:      \22compile_options\22: \22--EmitLLVMIR --printIR compilation_info.mlir\22
// CHECK-SAME:      \22accelerators\22: {}
// CHECK-SAME:      \22op_stats\22:

// CHECK: llvm.func @omCompilationInfo{{.*}}() -> !llvm.ptr
// CHECK:   {{.*}} = llvm.mlir.addressof @om_compilation_info_json
// CHECK:   llvm.return {{.*}} : !llvm.ptr

// ZOS:         llvm.mlir.global internal constant @om_compilation_info_json_compilation_info("\C0
// ZOS:         llvm.func @omCompilationInfo{{.*}}() -> !llvm.ptr
// ZOS:           {{.*}} = llvm.mlir.addressof @om_compilation_info_json
