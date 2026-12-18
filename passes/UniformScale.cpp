// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, ETH Zurich (Swiss National Supercomputing Centre, CSCS)
// Replace redundant FP8 weight-scale reads in pointer and descriptor dot loops.
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

using namespace mlir;
namespace tt = mlir::triton;

namespace {
Value unsplat(Value v) {
  auto splat = v.getDefiningOp<tt::SplatOp>();
  return splat ? splat.getSrc() : Value{};
}

bool constantIs(Value v, int64_t n) {
  llvm::APInt x;
  return matchPattern(v, m_ConstantInt(&x)) && x.getSExtValue() == n;
}

Value stripSignExt(Value v) {
  if (auto ex = v.getDefiningOp<arith::ExtSIOp>())
    return ex.getIn();
  return v;
}

struct Candidate {
  tt::LoadOp load;
  tt::ExpandDimsOp expand;
  tt::BroadcastOp broadcast;
  tt::AddPtrOp outer;
  arith::MulIOp offset;
  arith::DivSIOp div;
  Value base, stride, k, start, cols, group;
  int64_t width;

  bool match(tt::LoadOp op, scf::ForOp loop, int64_t *staticGroup = nullptr) {
    load = op;
    auto t = dyn_cast<RankedTensorType>(load.getType());
    if (!t || t.getRank() != 1 || !t.getElementType().isF32() ||
        t.getEncoding() || load.getMask() || load.getOther() ||
        load.getIsVolatile() || !load.getBoundaryCheck().empty() ||
        load.getPadding() || load.getCache() != tt::CacheModifier::NONE ||
        load.getEvict() != tt::EvictionPolicy::NORMAL ||
        !load->getDiscardableAttrDictionary().empty() || !load->hasOneUse())
      return false;
    width = t.getDimSize(0);
    if (width < 2 || width > INT32_MAX || !llvm::isPowerOf2_64(width))
      return false;
    expand = dyn_cast<tt::ExpandDimsOp>(*load->getUsers().begin());
    if (!expand || !expand->hasOneUse() || expand->getBlock() != loop.getBody())
      return false;
    broadcast = dyn_cast<tt::BroadcastOp>(*expand->getUsers().begin());
    if (!broadcast || broadcast->getBlock() != loop.getBody() ||
        cast<RankedTensorType>(broadcast.getType()).getEncoding())
      return false;

    auto inner = load.getPtr().getDefiningOp<tt::AddPtrOp>();
    if (!inner || inner->getBlock() != loop.getBody() || !inner->hasOneUse())
      return false;
    outer = inner.getPtr().getDefiningOp<tt::AddPtrOp>();
    k = unsplat(inner.getOffset());
    if (!outer || !k || !loop.isDefinedOutsideOfLoop(outer.getResult()))
      return false;
    base = unsplat(outer.getPtr());
    offset = outer.getOffset().getDefiningOp<arith::MulIOp>();
    if (!base || !offset || !isa<tt::PointerType>(base.getType()) ||
        cast<tt::PointerType>(base.getType()).getAddressSpace() != 1)
      return false;
    stride = unsplat(offset.getRhs());
    div = offset.getLhs().getDefiningOp<arith::DivSIOp>();
    if (!stride || !div ||
        (!stride.getType().isInteger(32) && !stride.getType().isInteger(64)))
      return false;
    if (staticGroup) {
      llvm::APInt groupSize;
      if (!matchPattern(div.getRhs(), m_ConstantInt(&groupSize)) ||
          !groupSize.isStrictlyPositive() || !groupSize.isSignedIntN(32))
        return false;
      *staticGroup = groupSize.getSExtValue();
    } else if (!constantIs(div.getRhs(), width)) {
      group = unsplat(div.getRhs());
      if (!group)
        return false;
    }
    auto rem = div.getLhs().getDefiningOp<arith::RemSIOp>();
    if (!rem)
      return false;
    auto sum = rem.getLhs().getDefiningOp<arith::AddIOp>();
    cols = unsplat(rem.getRhs());
    if (!sum || !cols)
      return false;
    start = unsplat(sum.getLhs());
    if (!start || !stripSignExt(start).getType().isInteger(32) ||
        !stripSignExt(cols).getType().isInteger(32))
      return false;
    auto range = stripSignExt(sum.getRhs()).getDefiningOp<tt::MakeRangeOp>();
    if (!range || range.getStart() != 0 || range.getEnd() != width ||
        !cast<RankedTensorType>(range.getType()).getElementType().isInteger(32))
      return false;
    // Multiplication by a power of two preserves alignment even after i32 wrap.
    auto mul = stripSignExt(start).getDefiningOp<arith::MulIOp>();
    return mul && constantIs(mul.getRhs(), width);
  }

  // Keep the read at its original position relative to the other loop loads.
  static void replaceLoad(IRRewriter &b, tt::LoadOp read, tt::ExpandDimsOp row,
                          tt::BroadcastOp bc, Value p, Value stepIndex,
                          bool atUse = false) {
    Location loc = read.getLoc();
    auto addr = read.getPtr().getDefiningOp<tt::AddPtrOp>();
    auto step = addr.getOffset().getDefiningOp<tt::SplatOp>();
    b.setInsertionPoint(read);
    Value ptr = tt::AddPtrOp::create(b, loc, p.getType(), p, stepIndex);
    Value scale = tt::LoadOp::create(b, loc, ptr, read.getCache(),
                                     read.getEvict(), false);
    if (atUse)
      b.setInsertionPoint(bc);
    b.replaceOpWithNewOp<tt::SplatOp>(bc, bc.getType(), scale);
    b.eraseOp(row);
    b.eraseOp(read);
    b.eraseOp(addr);
    if (step->use_empty() && step->getBlock() == ptr.getParentBlock())
      b.eraseOp(step);
  }

  void specialize(IRRewriter &b, int64_t groupSize) {
    b.setInsertionPoint(outer);
    Location loc = load.getLoc();
    // The launch proof bounds every origin in signed i32. Preserve the
    // original multiplication width for large weight-scale strides.
    Value origin = stripSignExt(start);
    Value q = arith::ConstantIntOp::create(b, loc, groupSize, 32);
    Value index = arith::DivSIOp::create(b, loc, origin, q);
    if (stride.getType().isInteger(64))
      index = arith::ExtSIOp::create(b, loc, stride.getType(), index);
    Value distance = arith::MulIOp::create(b, loc, index, stride);
    Value p = tt::AddPtrOp::create(b, loc, base.getType(), base, distance);
    replaceLoad(b, load, expand, broadcast, p, k, /*atUse=*/true);
    // Some of the scale address calculation may also feed the weight tile.
    for (Operation *op :
         {outer.getOperation(), offset.getOperation(), div.getOperation()})
      if (op->use_empty())
        b.eraseOp(op);
  }

  void version(scf::ForOp loop, IRRewriter &b) {
    b.setInsertionPoint(loop);
    Location loc = load.getLoc();
    auto wide = [&](Value v) -> Value {
      if (v.getType().isInteger(64))
        return v;
      return arith::ExtSIOp::create(b, loc, b.getI64Type(), v);
    };
    // Use the actual wrapped starting column. Widen before adding width so
    // the test is exact even at the signed i32 limit.
    Value first = wide(start);
    Value w = arith::ConstantIntOp::create(b, loc, width, 64);
    Value zero = arith::ConstantIntOp::create(b, loc, 0, 64);
    Value end = arith::AddIOp::create(b, loc, first, w);
    using P = arith::CmpIPredicate;
    Value nonneg = arith::CmpIOp::create(b, loc, P::sge, first, zero);
    Value full = arith::CmpIOp::create(b, loc, P::sle, end, wide(cols));
    Value ok = arith::AndIOp::create(b, loc, nonneg, full);
    if (group) {
      Value same = arith::CmpIOp::create(b, loc, P::eq, wide(group), w);
      ok = arith::AndIOp::create(b, loc, ok, same);
    }

    auto branch =
        scf::IfOp::create(b, loop.getLoc(), loop.getResultTypes(), ok, true);
    b.setInsertionPointToStart(branch.thenBlock());
    // All lanes now have ((start+i)%N)/group == start/width.
    Value divisor = arith::ConstantIntOp::create(
        b, loc, width, start.getType().getIntOrFloatBitWidth());
    Value index = arith::DivSIOp::create(b, loc, start, divisor);
    Value distance = arith::MulIOp::create(b, loc, index, stride);
    Value p = tt::AddPtrOp::create(b, loc, base.getType(), base, distance);

    IRMapping map;
    auto fast = cast<scf::ForOp>(b.clone(*loop, map));
    scf::YieldOp::create(b, loc, fast.getResults());
    replaceLoad(b, cast<tt::LoadOp>(map.lookup(load.getOperation())),
                cast<tt::ExpandDimsOp>(map.lookup(expand.getOperation())),
                cast<tt::BroadcastOp>(map.lookup(broadcast.getOperation())), p,
                map.lookupOrDefault(k));

    // Reuse the original loop for partial tiles and different scale widths.
    b.replaceAllUsesWith(loop.getResults(), branch.getResults());
    loop->moveBefore(branch.elseBlock(), branch.elseBlock()->end());
    b.setInsertionPointToEnd(branch.elseBlock());
    scf::YieldOp::create(b, loc, loop.getResults());
    // Keep vector pointer calculations off the fast path if private to the
    // loop.
    Operation *anchor = loop;
    for (Operation *op :
         {outer.getOperation(), offset.getOperation(), div.getOperation()}) {
      if (!op->hasOneUse() || !branch.getElseRegion().isAncestor(
                                  (*op->getUsers().begin())->getParentRegion()))
        break;
      op->moveBefore(anchor);
      anchor = op;
    }
  }
};

struct UniformScalePass
    : PassWrapper<UniformScalePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UniformScalePass)
  StringRef getArgument() const override { return "tt-version-uniform-scale"; }
  StringRef getDescription() const override {
    return "Guard a uniform FP8 weight-scale load outside a dot loop";
  }
  void runOnOperation() override {
    IRRewriter b(&getContext());
    SmallVector<scf::ForOp> loops;
    getOperation().walk([&](scf::ForOp loop) {
      // Only version flat, top-level dot loops. This also prevents another
      // application from versioning its own fallback.
      auto fp8 = [](tt::DotOp op) {
        return isa<Float8E4M3FNType>(
            cast<RankedTensorType>(op.getA().getType()).getElementType());
      };
      auto safeBody = [](Operation &op) {
        return !op.getNumRegions() &&
               (isa<scf::YieldOp, tt::LoadOp>(op) || isMemoryEffectFree(&op));
      };
      if (isa<tt::FuncOp>(loop->getParentOp()) && loop.getNumResults() &&
          llvm::any_of(loop.getBody()->getOps<tt::DotOp>(), fp8) &&
          llvm::all_of(*loop.getBody(), safeBody))
        loops.push_back(loop);
    });
    for (auto loop : loops) {
      for (auto op : loop.getBody()->getOps<tt::LoadOp>()) {
        Candidate c;
        if (c.match(op, loop)) {
          c.version(loop, b);
          break;
        }
      }
    }
  }
};

// Evaluate only the scalar i32 slice that computes a tile origin.
// Interpretation over the actual grid also covers the short last group of M
// blocks. No pointer, load, debug name or user-supplied expression participates
// in this proof.
struct LaunchProof {
  Value nArg, emArg;
  int32_t n, em, gridX;
  llvm::DenseMap<Value, int64_t> values;

  std::optional<int64_t> evaluate(Value v, int32_t pid, unsigned depth = 0) {
    if (!v.getType().isInteger(32) || depth > 48)
      return {};
    if (v == nArg)
      return n;
    if (v == emArg)
      return em;
    if (auto it = values.find(v); it != values.end())
      return it->second;
    Operation *op = v.getDefiningOp();
    if (!op)
      return {};
    if (auto id = dyn_cast<tt::GetProgramIdOp>(op)) {
      if (id.getAxisAsInt() == 0)
        return pid;
      return {};
    }
    if (auto c = dyn_cast<arith::ConstantIntOp>(op))
      return c.value();
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
             arith::RemSIOp, arith::MinSIOp>(op))
      return {};
    auto a = evaluate(op->getOperand(0), pid, depth + 1);
    if (!a)
      return {};
    auto b = evaluate(op->getOperand(1), pid, depth + 1);
    if (!b)
      return {};
    // Products of two signed i32 values fit in i64. Reject signed overflow
    // and undefined division before recording a result as an i32 fact.
    int64_t result;
    if (isa<arith::AddIOp>(op))
      result = *a + *b;
    else if (isa<arith::SubIOp>(op))
      result = *a - *b;
    else if (isa<arith::MulIOp>(op))
      result = *a * *b;
    else if (isa<arith::MinSIOp>(op))
      result = std::min(*a, *b);
    else {
      if (!*b || (*a == INT32_MIN && *b == -1))
        return {};
      result = isa<arith::DivSIOp>(op) ? *a / *b : *a % *b;
    }
    if (!llvm::isInt<32>(result))
      return {};
    values.try_emplace(v, result);
    return result;
  }

  bool uniform(const Candidate &c, int64_t groupSize) {
    if (stripSignExt(c.cols) != nArg)
      return false;
    for (int32_t pid = 0; pid < gridX; ++pid) {
      values.clear();
      auto first = evaluate(stripSignExt(c.start), pid);
      if (!first || *first < 0)
        return false;
      // In this interval the signed remainder is the identity. Since division
      // by a positive constant is monotone, checking both endpoints suffices.
      int64_t last = *first + c.width - 1;
      if (last >= n || *first / groupSize != last / groupSize)
        return false;
    }
    return true;
  }
};

// JIT specialization. The caller checks the actual launch before each use
// and keys both Triton caches on the argument bindings and the full grid.
struct SpecializeTMAScalePass
    : PassWrapper<SpecializeTMAScalePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SpecializeTMAScalePass)
  SpecializeTMAScalePass() = default;
  SpecializeTMAScalePass(const SpecializeTMAScalePass &p) : PassWrapper(p) {}

  Option<int> gridX{*this, "grid-x", llvm::cl::init(0)};
  Option<int> n{*this, "n", llvm::cl::init(0)};
  Option<int> em{*this, "em", llvm::cl::init(0)};
  Option<int> nIndex{*this, "n-arg", llvm::cl::init(-1)};
  Option<int> emIndex{*this, "em-arg", llvm::cl::init(-1)};

  StringRef getArgument() const override { return "tt-specialize-tma-scale"; }
  StringRef getDescription() const override {
    return "Scalarize uniform scales in one TMA dot loop for a checked launch";
  }

  void runOnOperation() override {
    // A bounded pilot for the one-entry TTIR emitted by Triton. Decline large
    // grids rather than letting the proof dominate JIT latency.
    auto funcs = getOperation().getOps<tt::FuncOp>();
    if (!llvm::hasSingleElement(funcs) || gridX <= 0 || gridX > 65536 ||
        n <= 0 || em <= 0 || nIndex < 0 || emIndex < 0 || nIndex == emIndex)
      return;
    auto fn = *funcs.begin();
    if (fn.isExternal() || !fn.isPublic() ||
        unsigned(std::max(nIndex.getValue(), emIndex.getValue())) >=
            fn.getNumArguments())
      return;
    Value cols = fn.getArgument(nIndex), rows = fn.getArgument(emIndex);
    if (!cols.getType().isInteger(32) || !rows.getType().isInteger(32))
      return;
    LaunchProof proof{cols, rows,  n,
                      em,   gridX, llvm::DenseMap<Value, int64_t>()};
    IRRewriter b(&getContext());
    fn.walk([&](scf::ForOp loop) {
      if (loop->getParentOp() != fn.getOperation() || !loop.getNumResults() ||
          !llvm::hasSingleElement(
              loop.getBody()->getOps<tt::DescriptorLoadOp>()) ||
          !llvm::any_of(loop.getBody()->getOps<tt::DotOp>(), [](tt::DotOp op) {
            return isa<Float8E4M3FNType>(
                cast<RankedTensorType>(op.getA().getType()).getElementType());
          }))
        return;
      for (Operation &op : *loop.getBody()) {
        if (op.getNumRegions() ||
            !(isa<scf::YieldOp, tt::LoadOp, tt::DescriptorLoadOp>(op) ||
              isMemoryEffectFree(&op)))
          return;
      }
      for (auto op : loop.getBody()->getOps<tt::LoadOp>()) {
        Candidate c;
        int64_t groupSize;
        if (c.match(op, loop, &groupSize) && proof.uniform(c, groupSize)) {
          c.specialize(b, groupSize);
          return;
        }
      }
    });
  }
};
} // namespace

void registerUniformScalePass() {
  PassRegistration<UniformScalePass>();
  PassRegistration<SpecializeTMAScalePass>();
}
