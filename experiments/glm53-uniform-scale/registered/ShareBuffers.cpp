// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
// Reuse the same pair of staged dot operands on both sides of a CTA-uniform if.
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"

using namespace mlir;
namespace tt = mlir::triton;
namespace tg = mlir::triton::gpu;
namespace nv = mlir::triton::nvidia_gpu;

namespace {
// A scalar need not be uniform. Accept only a small integer expression rooted
// in constants, kernel arguments and the program ID. Reject loads and calls.
bool uniform(Value predicate, tt::FuncOp kernel) {
  SmallVector<Value> work{predicate};
  llvm::SmallDenseSet<Value> seen;
  while (!work.empty()) {
    Value v = work.pop_back_val();
    if (!seen.insert(v).second)
      continue;
    if (!isa<IntegerType>(v.getType()))
      return false;
    if (auto arg = dyn_cast<BlockArgument>(v)) {
      if (arg.getOwner() != &kernel.front())
        return false;
      continue;
    }
    Operation *op = v.getDefiningOp();
    if (!isa<tt::GetProgramIdOp, arith::ConstantOp, arith::AddIOp,
             arith::SubIOp, arith::MulIOp, arith::DivSIOp, arith::RemSIOp,
             arith::MinSIOp, arith::ExtSIOp, arith::CmpIOp, arith::AndIOp>(op))
      return false;
    llvm::append_range(work, op->getOperands());
  }
  return true;
}

// Track indexed views through their last use. Every copy must be committed,
// and every asynchronous dot must be drained with both views still live.
bool localUses(tg::LocalAllocOp alloc, tg::LocalDeallocOp release,
               scf::ForOp loop) {
  bool copySeen = false, dotSeen = false;
  for (Operation *user : alloc->getUsers()) {
    if (user == release.getOperation())
      continue;
    auto view = dyn_cast<tg::MemDescIndexOp>(user);
    if (!view || view->use_empty())
      return false;
    for (Operation *consumer : view->getUsers()) {
      if (auto copy = dyn_cast<tg::AsyncCopyGlobalToLocalOp>(consumer)) {
        if (!copy->hasOneUse() ||
            !isa_and_nonnull<tg::AsyncCommitGroupOp>(copy->getNextNode()) ||
            *copy->getUsers().begin() != copy->getNextNode())
          return false;
        copySeen = true;
        continue;
      }
      if (consumer->getBlock() != loop.getBody())
        return false;
      if (auto dot = dyn_cast<nv::WarpGroupDotOp>(consumer)) {
        auto wait =
            dyn_cast_or_null<nv::WarpGroupDotWaitOp>(dot->getNextNode());
        if (!dot.getIsAsync() || !wait || wait.getPendings() != 0 ||
            !dot->hasOneUse() ||
            *dot->getUsers().begin() != wait.getOperation() ||
            !llvm::is_contained(wait.getInputs(), view.getResult()))
          return false;
        dotSeen = true;
        continue;
      }
      auto wait = dyn_cast<nv::WarpGroupDotWaitOp>(consumer);
      if (!wait || wait.getPendings() != 0)
        return false;
      for (Value v : wait.getResults())
        if (isa<tg::MemDescType>(v.getType()) && !v.use_empty())
          return false;
    }
  }
  return copySeen && dotSeen;
}

struct Arm {
  SmallVector<tg::LocalAllocOp> buffers;
  SmallVector<tg::LocalDeallocOp> frees;

  bool match(Block *block) {
    scf::ForOp loop;
    for (Operation &op : *block) {
      if (auto alloc = dyn_cast<tg::LocalAllocOp>(op)) {
        if (loop || alloc.getSrc() || !alloc.isSharedMemoryAlloc() ||
            !alloc.getType().getMutableMemory() ||
            !alloc->getDiscardableAttrDictionary().empty())
          return false;
        buffers.push_back(alloc);
      } else if (auto f = dyn_cast<scf::ForOp>(op)) {
        if (loop || llvm::any_of(*f.getBody(), [](Operation &nested) {
              return nested.getNumRegions() ||
                     isa<tg::LocalAllocOp, tg::LocalDeallocOp>(nested);
            }))
          return false;
        loop = f;
      } else if (auto release = dyn_cast<tg::LocalDeallocOp>(op)) {
        if (!release->getDiscardableAttrDictionary().empty())
          return false;
        frees.push_back(release);
      } else if (op.getNumRegions()) {
        return false;
      }
    }
    if (!loop || buffers.size() != 2 || frees.size() != 2)
      return false;
    // The async wait drains committed copies. Keep it inside the branch,
    // after the loop and immediately before the original frees.
    auto drain = dyn_cast_or_null<tg::AsyncWaitOp>(loop->getNextNode());
    if (!drain || drain.getNum() ||
        drain->getNextNode() != frees[0].getOperation() ||
        frees[0]->getNextNode() != frees[1].getOperation() ||
        frees[1]->getNextNode() != block->getTerminator())
      return false;
    for (unsigned i = 0; i < 2; ++i) {
      auto release = frees[1 - i];
      if (release.getSrc() != buffers[i].getResult() ||
          !localUses(buffers[i], release, loop))
        return false;
    }
    return true;
  }
};

struct ShareBuffersPass
    : PassWrapper<ShareBuffersPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ShareBuffersPass)
  StringRef getArgument() const override { return "ttg-share-branch-buffers"; }
  StringRef getDescription() const override {
    return "Reuse matching local buffers across uniform Hopper dot pipelines";
  }
  void runOnOperation() override {
    auto module = getOperation();
    auto ctas = module->getAttrOfType<IntegerAttr>("ttg.num-ctas");
    auto target = module->getAttrOfType<StringAttr>("ttg.target");
    if (!ctas || ctas.getInt() != 1 || !target ||
        target.getValue() != "cuda:90")
      return;
    SmallVector<scf::IfOp> candidates;
    module.walk([&](scf::IfOp branch) {
      auto fn = dyn_cast<tt::FuncOp>(branch->getParentOp());
      if (fn && fn.isPublic() && !branch.getElseRegion().empty() &&
          uniform(branch.getCondition(), fn))
        candidates.push_back(branch);
    });
    for (auto branch : candidates) {
      Arm left, right;
      if (!left.match(branch.thenBlock()) || !right.match(branch.elseBlock()))
        continue;
      bool same = true;
      for (auto [a, b] : llvm::zip(left.buffers, right.buffers))
        same &= a.getType() == b.getType() &&
                a->getAttrDictionary() == b->getAttrDictionary();
      if (!same)
        continue;

      // Keep the first branch's locations and the original deallocation order.
      // This preserves the two independent buffers within either pipeline.
      for (auto [a, b] : llvm::zip(left.buffers, right.buffers)) {
        a->moveBefore(branch);
        b.getResult().replaceAllUsesWith(a.getResult());
        b->erase();
      }
      for (auto f : right.frees)
        f->erase();
      for (auto f : llvm::reverse(left.frees))
        f->moveAfter(branch);
    }
  }
};
} // namespace

void registerShareBuffersPass() { PassRegistration<ShareBuffersPass>(); }
