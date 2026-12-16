// RUN: onnx-mlir --omit-compile-info --EmitLLVMIR --printIR %if system-zos %{--zos-char-mode=ebcdic%} %s | FileCheck %s --check-prefix=%if system-zos %{ZOS%} %else %{CHECK%}

module {
  func.func @main_graph(%arg0: tensor<?x?x?xf32>) -> tensor<?x?x?xf32> {
    %0 = "onnx.Relu"(%arg0) : (tensor<?x?x?xf32>) -> tensor<?x?x?xf32>
    onnx.Return %0 : tensor<?x?x?xf32>
  }
  "onnx.EntryPoint"() {func = @main_graph} : () -> ()

// CHECK:     om_compilation_info_json{{.*}}("{}\00")
// CHECK:     llvm.func @omCompilationInfo

// On a z/OS host the default target is z/OS: "{}" is emitted in EBCDIC.
// ZOS:       om_compilation_info_json{{.*}}("\C0\D0\00")
// ZOS:       llvm.func @omCompilationInfo
}

