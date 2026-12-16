/*
 * SPDX-License-Identifier: Apache-2.0
 */

//====------------- OpenInputFile.hpp - Open an input file ----------------===//
//
// Copyright 2026 The IBM Research Authors.
//
// =============================================================================
//
// Open an input file (.mlir, .json, .onnxtext) like mlir::openInputFile, but
// honor z/OS file tags.
//
// mlir::openInputFile reads in binary mode, since a .mlir file may also be
// MLIR bytecode. On z/OS, binary reads are never converted, so a text file
// tagged IBM-1047 (EBCDIC, e.g. after a text-mode copy) reaches the parser
// unconverted and fails with "unexpected character". Files tagged as text, or
// tagged IBM-1047, are read in text mode instead, which converts them to the
// ASCII the compiler works in. Other files (ASCII/UTF-8 tagged, binary,
// untagged) are read as before.
//
//===----------------------------------------------------------------------===//

#ifndef ONNX_MLIR_OPEN_INPUT_FILE_H
#define ONNX_MLIR_OPEN_INPUT_FILE_H

#include "mlir/Support/FileUtilities.h"
#include "llvm/Support/MemoryBuffer.h"

#include <memory>
#include <string>

#if defined(__MVS__)
#include <sys/stat.h>
#endif

namespace onnx_mlir {

inline std::unique_ptr<llvm::MemoryBuffer> openInputFile(
    llvm::StringRef inputFilename, std::string *errorMessage) {
#if defined(__MVS__)
  struct stat st;
  if (inputFilename != "-" && stat(inputFilename.str().c_str(), &st) == 0 &&
      (st.st_tag.ft_txtflag || st.st_tag.ft_ccsid == 1047)) {
    auto fileOrErr =
        llvm::MemoryBuffer::getFile(inputFilename, /*IsText=*/true);
    if (std::error_code error = fileOrErr.getError()) {
      if (errorMessage)
        *errorMessage = "cannot open input file '" + inputFilename.str() +
                        "': " + error.message();
      return nullptr;
    }
    return std::move(*fileOrErr);
  }
#endif
  return mlir::openInputFile(inputFilename, errorMessage);
}

} // namespace onnx_mlir

#endif
