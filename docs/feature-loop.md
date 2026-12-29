# Implementing a Ren feature

The main Codex session coordinates one request in the current checkout. From a terminal, start it with `just feature '<request>'`. Inside a session, run the steps directly. Delegated agents never start another loop or delegate work.

Use the project's `ren_ir_design` and `ren_implement` roles when available. If a role is unavailable, say which step you performed yourself. If the caller explicitly requires that role, report the missing role as a blocker after completing independent checks. Keep the existing branch and unrelated edits intact.

## 1. Define the acceptance case

Record the revision and existing changes. Write down the smallest real call that should work, its input, its expected observable result, and the requested target. For an internal compiler feature, its caller can be the next compiler stage. Capture any required precision, layout, compatibility, or performance bound. Resolve routine details from nearby callers and tests.

Try that call or the closest working case. If the checkout already satisfies the full request, run the acceptance case and report the evidence. Otherwise record where current support ends. For a performance goal, capture the baseline on the representative workload before editing.

## 2. Choose where to implement it

Trace the closest existing operation from its caller to the first missing capability. Before adding an Op, changing an IR contract, or deciding whether a lowering needs new IR, ask `ren_ir_design` for a read-only review. Send the smallest graph, the constraint, the target backends and one question. Wait for the recommendation and a test that could disprove it. Record the chosen design and why in the session. Skip this review for routine changes that preserve the contract.

| Area | Question to resolve |
| --- | --- |
| CKKS (`ren/ckks/`) | Can existing `Poly` operations express the scheme change? Check level, scale, and decoded precision where relevant. For changes to parameters, keys, or sampling, use a CKKS review to identify the affected security assumptions and their justification. |
| Polynomial and RNS primitives (`ren/poly.py`, `ren/ring.py`, `ren/rns.py`) | Can a single polynomial reproduce the required behavior? Establish the coefficient or residue result with an independent integer reference and check the relevant rounding or domain boundary. |
| Compiler (`ren/ir/`, `ren/engine/`) | Can existing ops and rewrite rules preserve the information the consumer needs? For a new op, identify its producer, consumer, and lowering. For a new pass, identify the input invariant and the point in the schedule that requires it. Consult tinygrad when an analogous UOp or pass would resolve a specific design question. |
| Backend (`ren/backends/`) | Follow the requested target from dispatch to the generated or specialized implementation. Check for reusable lowering before editing a kernel. Compare another GPU-CKKS implementation when its handling of a measured bottleneck could change the design. |

## 3. Delegate implementation

Give `ren_implement` the acceptance cases, baseline, chosen design, affected paths and required checks. It is the sole writer across the affected layers. Ask it to return one of the statuses below with the commands, results and any skipped checks. Wait for its response before reviewing or resuming work.

1. Choose one caller-visible piece of the feature. Reuse a test that exercises it or add a focused one when existing coverage misses the new behavior. Establish what happens on the original implementation.
2. Implement the smallest end-to-end change for that case and run it on the requested target. Use the normal entry point so dispatch, lowering, and execution participate wherever applicable.
3. On failure, compare expected and observed results at the first relevant layer, make the next edit, and rerun the same case. If the failure repeats, reduce the input or inspect an intermediate value to distinguish the remaining hypotheses. On success, pick the next unmet acceptance condition and repeat.
4. Run the affected suites and repository checks from [AGENTS.md](../AGENTS.md). For a performance goal, repeat the baseline measurement with the same workload, parameters, device, and timing method.

## 4. Review and route the result

| Implementation result | Coordinator action |
| --- | --- |
| `NEEDS_IR_DESIGN` | Send the failing graph, blocking rule and unresolved question to `ren_ir_design`. Decide using its review, then resume the same implementer with the decision and discriminating test. |
| `IMPLEMENTED` | Review the actual diff, including new files, against the starting state. Independently rerun the acceptance cases on the requested targets. Send any concrete regression or unmet case back to the implementer with expected and observed results. |
| `ALREADY_SUPPORTED` | Independently reproduce all requested behavior on the original checkout. Check that the task introduced no changes. |
| `BLOCKED` | Verify the blocker and try available alternatives. Resume the relevant step if resolved. Complete any independent checks. |

Keep ordinary test failures with the implementer. After three attempts at the same failure without new evidence, stop repeating that approach. Escalate an unresolved IR question once with the evidence, or report the remaining blocker. Carry the attempt count across handoffs.

For example, a request to support `RESCALE` on a new backend can use `Poly.rescale(target_moduli)` as its acceptance call. The integer reference and rounding-boundary cases in [test_poly.py](../tests/primitives/test_poly.py) provide expected coefficients. Run the case through the new backend to verify integration.

## 5. Report the outcome

Start the final response with exactly one plain line containing `IMPLEMENTED`, `ALREADY_SUPPORTED` or `BLOCKED`. The terminal recipe returns success only for the first two. Use them only when the coordinator has verified every acceptance condition. A skipped target check remains pending. Explain the observable behavior, role participation, design decisions, commands and results. For `BLOCKED`, include the exact blocker, pending case and how to resume.
