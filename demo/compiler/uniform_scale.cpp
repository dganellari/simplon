// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
// Reduced TTIR experiment. Triton operations use generic MLIR syntax, so the
// standalone driver can run with stock MLIR before testing the real backend.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

namespace {
Operation *producer(Value v, StringRef name, unsigned arity) {
  Operation *op = v.getDefiningOp();
  if (!op || op->getName().getStringRef() != name ||
      op->getNumOperands() != arity || op->getNumResults() != 1)
    return nullptr;
  return op;
}

Value unsplat(Value v) {
  auto *op = producer(v, "tt.splat", 1);
  return op ? op->getOperand(0) : Value();
}

bool isConstant(Value v, int64_t number) {
  llvm::APInt value;
  return matchPattern(v, m_ConstantInt(&value)) && value == number;
}

// The caller supplies the exclusive upper bound on tile IDs. Prove
// every lane of ((pid * W + range(W)) % N) / W equals pid, with no overflow.
Value uniformGroup(Value index, int64_t width, func::FuncOp fn) {
  auto div = index.getDefiningOp<arith::DivSIOp>();
  if (!div || !isConstant(div.getRhs(), width))
    return {};
  auto rem = div.getLhs().getDefiningOp<arith::RemSIOp>();
  if (!rem)
    return {};
  auto add = rem.getLhs().getDefiningOp<arith::AddIOp>();
  Value n = unsplat(rem.getRhs());
  if (!add || !n || !n.getType().isInteger(64))
    return {};
  llvm::APInt cols;
  if (!matchPattern(n, m_ConstantInt(&cols)) || !cols.isStrictlyPositive() ||
      cols.getSExtValue() > INT32_MAX || cols.getSExtValue() % width)
    return {};
  auto lane = add.getRhs().getDefiningOp<arith::ExtSIOp>();
  Value base = unsplat(add.getLhs());
  if (!lane || !base)
    return {};
  auto *range = producer(lane.getIn(), "tt.make_range", 0);
  if (!range ||
      range->getAttr("start") !=
          IntegerAttr::get(IntegerType::get(fn.getContext(), 32), 0) ||
      range->getAttr("end") !=
          IntegerAttr::get(IntegerType::get(fn.getContext(), 32), width))
    return {};
  auto extend = base.getDefiningOp<arith::ExtSIOp>();
  if (!extend)
    return {};
  auto mul = extend.getIn().getDefiningOp<arith::MulIOp>();
  if (!mul || !isConstant(mul.getRhs(), width) ||
      !mul.getLhs().getType().isInteger(32))
    return {};
  auto pid = dyn_cast<BlockArgument>(mul.getLhs());
  if (!pid || pid.getOwner() != &fn.front())
    return {};
  auto limit = fn.getArgAttrOfType<IntegerAttr>(pid.getArgNumber(),
                                                "proof.nonnegative_upper");
  if (!limit || !limit.getType().isInteger(64) || limit.getInt() <= 0 ||
      limit.getInt() > cols.getSExtValue() / width)
    return {};
  return pid;
}

struct UniformScale : PassWrapper<UniformScale, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UniformScale)
  void runOnOperation() override {
    auto fn = getOperation();
    IRRewriter builder(&getContext());
    // Rewriting a load also removes its next two users. Collect candidates
    // before modifying the block so the walk never keeps a stale iterator.
    SmallVector<Operation *> loads;
    fn.walk([&](Operation *op) {
      if (op->getName().getStringRef() == "tt.load")
        loads.push_back(op);
    });
    for (Operation *op : loads)
      rewrite(fn, op, builder);
  }

  void rewrite(func::FuncOp fn, Operation *op, IRRewriter &builder) {
    if (op->getName().getStringRef() != "tt.load" ||
        op->getNumOperands() != 1 || op->getNumResults() != 1 ||
        !op->getAttrs().empty() || !op->hasOneUse())
      return;
    auto type = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!type || type.getRank() != 1 || !type.getElementType().isF32() ||
        type.getDimSize(0) <= 1 || type.getDimSize(0) > INT32_MAX ||
        type.getEncoding())
      return;
    auto *kPtr = producer(op->getOperand(0), "tt.addptr", 2);
    if (!kPtr)
      return;
    auto *groupPtr = producer(kPtr->getOperand(0), "tt.addptr", 2);
    Value k = unsplat(kPtr->getOperand(1));
    if (!groupPtr || !k || !k.getType().isInteger(32))
      return;
    Value base = unsplat(groupPtr->getOperand(0));
    auto offset = groupPtr->getOperand(1).getDefiningOp<arith::MulIOp>();
    if (!base || !offset || !fn->hasAttrOfType<UnitAttr>("proof.readonly"))
      return;
    Value stride = unsplat(offset.getRhs());
    if (offset.getType() != RankedTensorType::get(type.getShape(), builder.getI64Type()))
      return;
    Value pid = uniformGroup(offset.getLhs(), type.getDimSize(0), fn);
    if (!pid || !stride || !stride.getType().isInteger(64))
      return;
    auto *expand = *op->getUsers().begin();
    if (expand->getName().getStringRef() != "tt.expand_dims" ||
        expand->getNumOperands() != 1 || expand->getNumResults() != 1 ||
        !expand->hasOneUse())
      return;
    auto *broadcast = *expand->getUsers().begin();
    if (broadcast->getName().getStringRef() != "tt.broadcast" ||
        broadcast->getNumOperands() != 1 || broadcast->getNumResults() != 1)
      return;
    // Preserve the two pointer additions and the original load position.
    builder.setInsertionPoint(op);
    Location loc = op->getLoc();
    auto emit = [&](StringRef name, ValueRange inputs, Type result) {
      OperationState state(loc, name);
      state.addOperands(inputs);
      state.addTypes(result);
      return builder.create(state)->getResult(0);
    };
    Value idx = builder.create<arith::ExtSIOp>(loc, builder.getI64Type(), pid);
    Value step = builder.create<arith::MulIOp>(loc, idx, stride);
    Value block = emit("tt.addptr", {base, step}, base.getType());
    Value ptr = emit("tt.addptr", {block, k}, base.getType());
    Value scale = emit("tt.load", {ptr}, type.getElementType());
    Value result = emit("tt.splat", {scale}, broadcast->getResult(0).getType());
    builder.replaceOp(broadcast, result);
    builder.eraseOp(expand);
    builder.eraseOp(op);
  }
};
} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    llvm::errs() << "Usage: scale-opt input.mlir\n";
    return 2;
  }
  MLIRContext context;
  context.loadDialect<arith::ArithDialect, func::FuncDialect>();
  context.allowUnregisteredDialects();
  auto m = parseSourceFile<ModuleOp>(argv[1], &context);
  if (!m || failed(verify(*m)))
    return 1;
  PassManager pm(&context);
  pm.addNestedPass<func::FuncOp>(std::make_unique<UniformScale>());
  if (failed(pm.run(*m)) || failed(verify(*m)))
    return 1;
  m->print(llvm::outs());
  return 0;
}
