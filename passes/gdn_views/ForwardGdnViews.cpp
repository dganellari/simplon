// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;

namespace {
// The importer owns the ABI. Its external consumer observes logical BF16
// elements only, never retains pointers and writes to disjoint storage.
constexpr StringLiteral consumer = "simplon_gdn_read_v1";

struct Input {
  memref::CastOp cast;
  memref::CopyOp copy;
  memref::AllocOp alloc;
  memref::DeallocOp free;
};

// Recognize a closed packing region. An unknown operation, including a write
// through another view or a synchronization, invalidates the whole rewrite.
static bool forwardViews(func::FuncOp fn, func::FuncOp target) {
  if (fn.isExternal() || !fn.getBody().hasOneBlock() ||
      !fn->hasAttrOfType<UnitAttr>("simplon.mixed_decode"))
    return false;
  Block &block = fn.front();
  auto calls = block.getOps<func::CallOp>();
  if (!llvm::hasSingleElement(calls))
    return false;
  func::CallOp call = *calls.begin();
  if (call.getCallee() != target.getName() || call.getNumOperands() != 5 ||
      call.getNumResults() || !isa<func::ReturnOp>(block.getTerminator()))
    return false;

  SmallVector<Input, 5> inputs;
  llvm::SmallPtrSet<Operation *, 32> matched;
  matched.insert(call);
  matched.insert(block.getTerminator());
  int64_t rows = -1;
  // Packing can satisfy an alignment promise which a view cannot.
  if (target.getArgAttrs() || call->hasAttr("arg_attrs"))
    return false;
  for (Value arg : call.getOperands()) {
    auto cast = arg.getDefiningOp<memref::CastOp>();
    if (!cast || !arg.hasOneUse())
      return false;
    auto alloc = cast.getSource().getDefiningOp<memref::AllocOp>();
    if (!alloc || !matched.insert(alloc).second)
      return false;
    memref::CopyOp copy;
    memref::DeallocOp free;
    for (Operation *user : alloc->getUsers()) {
      if (user == cast)
        continue;
      if (auto c = dyn_cast<memref::CopyOp>(user); c && !copy)
        copy = c;
      else if (auto d = dyn_cast<memref::DeallocOp>(user); d && !free)
        free = d;
      else
        return false;
    }
    if (!copy || !free || copy.getTarget() != alloc.getResult() ||
        copy->getBlock() != &block || free->getBlock() != &block ||
        !copy->isBeforeInBlock(call) || !call->isBeforeInBlock(free))
      return false;
    auto view = copy.getSource().getDefiningOp<memref::SubViewOp>();
    if (!view || !isa<BlockArgument>(view.getSource()) ||
        !view.getResult().hasOneUse())
      return false;
    auto type = view.getType();
    auto src = view.getSourceType();
    if (!src.hasStaticShape() || src.getRank() != 2 ||
        !src.getLayout().isIdentity() || type.getRank() != 2 ||
        !type.hasStaticShape())
      return false;
    for (unsigned dim = 0; dim != 2; ++dim) {
      auto begin = view.getStaticOffsets()[dim];
      if (begin < 0 || view.getStaticStrides()[dim] != 1 ||
          begin > src.getDimSize(dim) - type.getDimSize(dim))
        return false;
    }
    auto dst = dyn_cast<MemRefType>(arg.getType());
    if (!dst || dst.getRank() != 2 ||
        !alloc.getType().getLayout().isIdentity() ||
        !type.getElementType().isBF16() || type.getMemorySpace() ||
        type.getShape() != alloc.getType().getShape() ||
        !memref::CastOp::areCastCompatible(TypeRange{type}, TypeRange{dst}))
      return false;
    SmallVector<int64_t> abi;
    int64_t abiOffset;
    if (failed(getStridesAndOffset(dst, abi, abiOffset)) ||
        !ShapedType::isDynamic(abiOffset) || !ShapedType::isDynamic(abi[0]) ||
        abi[1] != 1)
      return false;
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(getStridesAndOffset(type, strides, offset)) ||
        strides.size() != 2 || strides[1] != 1 || offset < 0 ||
        type.getDimSize(1) <= 0 || strides[0] < type.getDimSize(1) ||
        type.getDimSize(0) <= 1 || (rows >= 0 && rows != type.getDimSize(0)))
      return false;
    rows = type.getDimSize(0);
    matched.insert(view);
    matched.insert(cast);
    matched.insert(copy);
    matched.insert(free);
    inputs.push_back({cast, copy, alloc, free});
  }
  if (llvm::any_of(block,
                   [&](Operation &op) { return !matched.contains(&op); }))
    return false;

  // Commit only after proving all five inputs safe. The consumer sees the
  // same shape and element type through a dynamic-stride descriptor.
  for (auto &in : inputs) {
    in.cast.getSourceMutable().set(in.copy.getSource());
    in.copy.erase();
    in.free.erase();
    in.alloc.erase();
  }
  return true;
}

struct ForwardGdnViews : PassWrapper<ForwardGdnViews, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ForwardGdnViews)
  StringRef getArgument() const final { return "simplon-forward-gdn-views"; }
  StringRef getDescription() const final {
    return "Forward strided inputs to a verified GDN consumer";
  }
  void runOnOperation() override {
    auto mod = getOperation();
    auto target = mod.lookupSymbol<func::FuncOp>(consumer);
    if (!target || !target.isExternal() || !target.isPrivate() ||
        !target->hasAttrOfType<UnitAttr>("simplon.readonly_nocapture"))
      return;
    for (auto fn : mod.getOps<func::FuncOp>())
      forwardViews(fn, target);
  }
};
} // namespace

int main(int argc, char **argv) {
  DialectRegistry registry;
  registry.insert<func::FuncDialect, memref::MemRefDialect>();
  PassRegistration<ForwardGdnViews>();
  return failed(
      MlirOptMain(argc, argv, "Simplon launch optimizer\n", registry));
}
