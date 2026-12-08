// RUN: onnx-mlir-opt --convert-krnl-to-affine --lower-affine --int-range-optimizations --arith-unsigned-when-equivalent --arith-unsigned-when-equivalent --canonicalize %s -split-input-file | FileCheck %s

// GROUND-ALL: -c="-O3 -parallel"

// The index recovery of a collapsed loop, after lower-affine and the integer
// range optimizations that the compiler runs right after it (see
// addKrnlToLLVMPasses). The fused index starts at 0 with step 1, and the inner
// trip counts are clamped to at least 1 when the collapse is resolved, so the
// range analysis proves every divide and remainder of the recovery
// non-negative and makes them unsigned, without the sign fix-ups of the
// signed floordiv and mod.
//
// Ground with the passes on vs off (same file, two compiles):
//   utils/GroundLitTest.py -r="--int-range-opt=none" -t="" <this file>

// -----

// GROUND-THIS: -shape-info=0:4x5x6

// All three dimensions dynamic: both divisors are runtime trip counts.
func.func @collapse_dynamic_unsigned(%arg0: memref<?x?x?xf32> {onnx.name = "x"}) -> (memref<?x?x?xf32> {onnx.name = "y"}) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %d0 = memref.dim %arg0, %c0 : memref<?x?x?xf32>
  %d1 = memref.dim %arg0, %c1 : memref<?x?x?xf32>
  %d2 = memref.dim %arg0, %c2 : memref<?x?x?xf32>
  %alloc = memref.alloc(%d0, %d1, %d2) alignment = 16 : memref<?x?x?xf32>
  %ii, %jj, %kk = krnl.define_loops 3
  %ff = krnl.collapse(%ii, %jj, %kk) : (!krnl.loop, !krnl.loop, !krnl.loop) -> !krnl.loop
  krnl.iterate(%ff) with (%ii -> %i = 0 to %d0, %jj -> %j = 0 to %d1, %kk -> %k = 0 to %d2) {
    %a, %b, %c = krnl.get_induction_var_value(%ff) : (!krnl.loop) -> (index, index, index)
    %v = krnl.load %arg0[%a, %b, %c] : memref<?x?x?xf32>
    %w = arith.addf %v, %v : f32
    krnl.store %w, %alloc[%a, %b, %c] : memref<?x?x?xf32>
  }
  return %alloc : memref<?x?x?xf32>

// CHECK-LABEL:  func.func @collapse_dynamic_unsigned
// CHECK-SAME:   ([[PARAM_0_:%.+]]: memref<?x?x?xf32> {onnx.name = "x"}) -> (memref<?x?x?xf32> {onnx.name = "y"}) attributes {llvm.emit_c_interface} {
// CHECK-DAG:       [[CST_0_:%.+]] = arith.constant 0 : index
// CHECK-DAG:       [[CST_1_:%.+]] = arith.constant 1 : index
// CHECK-DAG:       [[CST_2_:%.+]] = arith.constant 2 : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[VAR_dim_:%.+]] = memref.dim [[PARAM_0_]], [[CST_0_]] : memref<?x?x?xf32>
// CHECK-DAG:       [[VAR_dim_0_:%.+]] = memref.dim [[PARAM_0_]], [[CST_1_]] : memref<?x?x?xf32>
// CHECK-DAG:       [[VAR_dim_1_:%.+]] = memref.dim [[PARAM_0_]], [[CST_2_]] : memref<?x?x?xf32>
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:       [[RES_:%.+]] = memref.alloc([[VAR_dim_]], [[VAR_dim_0_]], [[VAR_dim_1_]]) alignment = 16 : memref<?x?x?xf32>
// CHECK-DAG:       [[VAR_0_:%.+]] = arith.maxui [[VAR_dim_0_]], [[CST_1_]] : index
// CHECK-DAG:       [[VAR_1_:%.+]] = arith.maxui [[VAR_dim_1_]], [[CST_1_]] : index
// CHECK-DAG:       [[VAR_2_:%.+]] = arith.muli [[VAR_dim_0_]], [[VAR_dim_]] overflow<nsw> : index
// CHECK:           [[VAR_3_:%.+]] = arith.muli [[VAR_2_]], [[VAR_dim_1_]] overflow<nsw> : index
// CHECK:           scf.for [[I_0_:%.+]] = [[CST_0_]] to [[VAR_3_]] step [[CST_1_]] {
// CHECK-DAG:         [[VAR_4_:%.+]] = arith.remui [[I_0_]], [[VAR_1_]] : index
// CHECK-DAG:         [[VAR_5_:%.+]] = arith.divui [[I_0_]], [[VAR_1_]] : index
// CHECK-NOT: separator of consecutive DAGs
// CHECK-DAG:         [[VAR_6_:%.+]] = arith.remui [[VAR_5_]], [[VAR_0_]] : index
// CHECK-DAG:         [[VAR_7_:%.+]] = arith.divui [[VAR_5_]], [[VAR_0_]] : index
// CHECK:             [[LOAD_PARAM_0_MEM_:%.+]] = memref.load [[PARAM_0_]]{{.}}[[VAR_7_]], [[VAR_6_]], [[VAR_4_]]{{.}} : memref<?x?x?xf32>
// CHECK:             [[VAR_9_:%.+]] = arith.addf [[LOAD_PARAM_0_MEM_]], [[LOAD_PARAM_0_MEM_]] : f32
// CHECK:             memref.store [[VAR_9_]], [[RES_]]{{.}}[[VAR_7_]], [[VAR_6_]], [[VAR_4_]]{{.}} : memref<?x?x?xf32>
// CHECK:           }
// CHECK:           return [[RES_]] : memref<?x?x?xf32>
// CHECK:         }
}
