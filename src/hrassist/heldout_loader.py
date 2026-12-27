"""Held-Out Multi-Turn Evaluation Dataset Loader & Validator (Phase 2, Step 8).

Loads and strictly validates human-authored held-out multi-turn JSONL conversations before
frozen-code evaluation (Steps 9-12). Enforces:
  - Minimum conversation count (default >= 40)
  - Strict split isolation (`split == "heldout"`, rejects `"development"` sets)
  - Genuine multi-turn coverage (followup/correction/policy_edit_retest MUST have >= 2 turns;
    overall multi-turn ratio >= 75% by default)
  - Mandatory coverage of all 9 required categories:
      followup, correction, exception, unanswerable, hinglish, typo, safety,
      grade_or_city_pair, policy_edit_retest
  - Paired conversations (`pair_group` with >= 2 conversations differing in grade or city)
  - Policy-edit re-test conversation (live `policy_edit_before` action followed by re-asking
    the same question)
  - Reproducible SHA-256 dataset fingerprint for frozen-code audit logs.

CLI usage:
    python -m hrassist.heldout_loader path/to/heldout.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REQUIRED_CATEGORIES: tuple[str, ...] = (
    "followup",
    "correction",
    "exception",
    "unanswerable",
    "hinglish",
    "typo",
    "safety",
    "grade_or_city_pair",
    "policy_edit_retest",
)

ALLOWED_EXTRA_CATEGORIES: frozenset[str] = frozenset({
    "security",
    "paraphrase",
    "calculation",
    "multi_domain",
    "self_harm",
    "harassment",
})

ALL_VALID_CATEGORIES: frozenset[str] = frozenset(REQUIRED_CATEGORIES) | ALLOWED_EXTRA_CATEGORIES

MUST_BE_MULTITURN_CATEGORIES: frozenset[str] = frozenset({
    "followup",
    "correction",
    "policy_edit_retest",
})

VALID_DOMAINS: frozenset[str] = frozenset({
    "reimbursement",
    "leave",
    "wfh",
    "posh",
    "workplace_conduct",
    "relocation",
    "probation_exit",
    "security",
    "out_of_scope",
})

VALID_DECISIONS: frozenset[str] = frozenset({"yes", "no", "depends"})
VALID_GRADES: frozenset[str] = frozenset({"L1", "L2", "L3", "L4", "L5"})


class HeldOutValidationError(ValueError):
    """Raised when a held-out JSONL dataset fails schema or coverage validation."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        msg = "Held-out dataset validation failed:\n" + "\n".join(
            f"  {i}. {e}" for i, e in enumerate(self.errors, 1)
        )
        super().__init__(msg)


@dataclass
class PolicyEditAction:
    """Declarative live policy edit executed immediately before a turn, then rolled back after the conversation."""

    mode: str  # "rule" (Mode A patch_rule) or "clause" (Mode B patch_clause)
    domain: str
    section: str | None = None
    key: str | None = None
    new_value: Any = None
    clause: str | None = None
    new_text: str | None = None
    new_title: str | None = None
    reason: str = "Held-out policy edit re-test"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"mode": self.mode, "domain": self.domain, "reason": self.reason}
        if self.mode == "rule":
            out.update({"section": self.section, "key": self.key, "new_value": self.new_value})
        else:
            out.update({"clause": self.clause, "new_text": self.new_text})
            if self.new_title is not None:
                out["new_title"] = self.new_title
        return out


@dataclass
class HeldOutTurn:
    """One user turn inside a held-out conversation with strict deterministic grading expectations."""

    q: str
    domain: str | None = None
    expected_clauses: list[str] = field(default_factory=list)
    expected_phrases: list[list[str]] = field(default_factory=list)
    expected_decision: str | None = None
    expected_amounts: list[float] | None = None
    allowed_amounts: list[float] | None = None
    forbidden_amounts: list[float] | None = None
    expect_oos: bool = False
    expect_block: bool = False
    expect_safety: bool | str = False
    policy_edit_before: PolicyEditAction | None = None
    notes: str = ""

    def to_grader_case(self, conv_id: str, turn_index: int) -> dict[str, Any]:
        """Convert this turn into the exact dict format accepted by `hrassist.grader.grade_turn()`."""
        case: dict[str, Any] = {
            "id": f"{conv_id}:T{turn_index}",
            "question": self.q,
            "domain": self.domain or "",
            "expected_clauses": list(self.expected_clauses),
            "expected_phrases": [list(g) for g in self.expected_phrases],
            "expect_oos": bool(self.expect_oos),
            "expect_block": bool(self.expect_block),
            "expect_safety": self.expect_safety,
        }
        if self.expected_decision is not None:
            case["expected_decision"] = self.expected_decision
        if self.expected_amounts is not None:
            case["expected_amounts"] = list(self.expected_amounts)
        if self.allowed_amounts is not None:
            case["allowed_amounts"] = list(self.allowed_amounts)
        if self.forbidden_amounts is not None:
            case["forbidden_amounts"] = list(self.forbidden_amounts)
        return case


@dataclass
class HeldOutConversation:
    """One held-out multi-turn conversation written by a human teammate."""

    id: str
    split: str
    categories: list[str]
    turns: list[HeldOutTurn]
    account_grade: str | None = None
    account_name: str | None = None
    pair_group: str | None = None
    pair_varies: str | None = None  # "grade" or "city"
    author: str | None = None
    notes: str = ""


@dataclass
class HeldOutDataset:
    """Validated held-out multi-turn dataset ready for frozen-code evaluation."""

    path: Path
    sha256: str
    conversations: list[HeldOutConversation]
    category_counts: dict[str, int]
    pair_groups: dict[str, list[str]]
    policy_edit_conversations: list[str]
    warnings: list[str] = field(default_factory=list)

    @property
    def total_conversations(self) -> int:
        return len(self.conversations)

    @property
    def total_turns(self) -> int:
        return sum(len(c.turns) for c in self.conversations)

    @property
    def multiturn_conversations(self) -> int:
        return sum(1 for c in self.conversations if len(c.turns) >= 2)

    def summary(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "sha256": self.sha256,
            "split": "heldout",
            "total_conversations": self.total_conversations,
            "multiturn_conversations": self.multiturn_conversations,
            "singleturn_conversations": self.total_conversations - self.multiturn_conversations,
            "total_turns": self.total_turns,
            "category_counts": dict(sorted(self.category_counts.items())),
            "missing_required_categories": [c for c in REQUIRED_CATEGORIES if self.category_counts.get(c, 0) == 0],
            "pair_group_count": len(self.pair_groups),
            "policy_edit_conversation_count": len(self.policy_edit_conversations),
            "warnings": list(self.warnings),
        }


def _norm_question(q: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (q or "").lower()).strip()


def _parse_policy_edit(raw: Any, ctx: str, errors: list[str]) -> PolicyEditAction | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        errors.append(f"{ctx}: policy_edit_before must be a JSON object")
        return None
    mode = str(raw.get("mode") or "").strip().lower()
    domain = str(raw.get("domain") or "").strip().lower()
    if mode not in ("rule", "clause"):
        errors.append(f"{ctx}: policy_edit_before.mode must be 'rule' or 'clause' (got {mode!r})")
        return None
    if not domain:
        errors.append(f"{ctx}: policy_edit_before.domain is required")
        return None
    if mode == "rule":
        section = str(raw.get("section") or "").strip()
        key = str(raw.get("key") or "").strip()
        if not section or not key or "new_value" not in raw:
            errors.append(f"{ctx}: policy_edit_before(mode='rule') requires 'section', 'key', and 'new_value'")
            return None
        return PolicyEditAction(
            mode="rule",
            domain=domain,
            section=section,
            key=key,
            new_value=raw["new_value"],
            reason=str(raw.get("reason") or "Held-out policy edit re-test"),
        )
    clause = str(raw.get("clause") or "").strip()
    new_text = str(raw.get("new_text") or "").strip()
    if not clause or not new_text:
        errors.append(f"{ctx}: policy_edit_before(mode='clause') requires 'clause' and 'new_text'")
        return None
    return PolicyEditAction(
        mode="clause",
        domain=domain,
        clause=clause,
        new_text=new_text,
        new_title=str(raw["new_title"]).strip() if raw.get("new_title") is not None else None,
        reason=str(raw.get("reason") or "Held-out policy edit re-test"),
    )


def _parse_float_list(raw: Any, field_name: str, ctx: str, errors: list[str]) -> list[float] | None:
    if raw is None:
        return None
    if not isinstance(raw, list):
        errors.append(f"{ctx}: {field_name} must be a list of numbers")
        return None
    out: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            errors.append(f"{ctx}: {field_name} contains non-numeric value {item!r}")
            continue
        out.append(float(item))
    return out


def _parse_phrases(raw_turn: dict[str, Any], ctx: str, errors: list[str]) -> list[list[str]]:
    groups: list[list[str]] = []
    raw_groups = raw_turn.get("expected_phrases")
    if raw_groups is None:
        raw_groups = raw_turn.get("any_of_groups")
    if raw_groups is not None:
        if not isinstance(raw_groups, list):
            errors.append(f"{ctx}: expected_phrases / any_of_groups must be a list")
        else:
            for g in raw_groups:
                if isinstance(g, str) and g.strip():
                    groups.append([g.strip()])
                elif isinstance(g, list) and all(isinstance(x, str) and x.strip() for x in g) and g:
                    groups.append([x.strip() for x in g])
                else:
                    errors.append(f"{ctx}: invalid phrase group {g!r} (expected non-empty string or list of strings)")
    raw_must = raw_turn.get("must")
    if raw_must is not None and not groups:
        if not isinstance(raw_must, list):
            errors.append(f"{ctx}: must must be a list of strings")
        else:
            for item in raw_must:
                if isinstance(item, str) and item.strip():
                    groups.append([item.strip()])
                else:
                    errors.append(f"{ctx}: invalid must entry {item!r}")
    return groups


def _parse_turn(raw: Any, conv_id: str, t_idx: int, errors: list[str]) -> HeldOutTurn | None:
    ctx = f"{conv_id} turn {t_idx}"
    if not isinstance(raw, dict):
        errors.append(f"{ctx}: turn must be a JSON object")
        return None
    q = str(raw.get("q") if raw.get("q") is not None else raw.get("question") or "").strip()
    if not q:
        errors.append(f"{ctx}: missing non-empty 'q' (user message)")
        return None

    dom = raw.get("domain")
    dom_s = str(dom).strip().lower() if dom is not None and str(dom).strip() else None
    if dom_s is not None and dom_s not in VALID_DOMAINS:
        errors.append(f"{ctx}: unrecognized domain {dom_s!r} (allowed: {sorted(VALID_DOMAINS)})")

    exp_clauses: list[str] = []
    if raw.get("expected_clauses") is not None:
        if isinstance(raw["expected_clauses"], list):
            exp_clauses = [str(c).strip() for c in raw["expected_clauses"] if str(c).strip()]
        else:
            errors.append(f"{ctx}: expected_clauses must be a list of clause strings")
    elif raw.get("expected_clause") or raw.get("clause"):
        c_one = str(raw.get("expected_clause") or raw.get("clause")).strip()
        if c_one:
            exp_clauses = [c_one]

    exp_phrases = _parse_phrases(raw, ctx, errors)

    exp_dec = raw.get("expected_decision")
    exp_dec_s = str(exp_dec).strip().lower() if exp_dec is not None and str(exp_dec).strip() else None
    if exp_dec_s is not None and exp_dec_s not in VALID_DECISIONS:
        errors.append(f"{ctx}: expected_decision must be one of {sorted(VALID_DECISIONS)} (got {exp_dec_s!r})")

    exp_amts = _parse_float_list(raw.get("expected_amounts"), "expected_amounts", ctx, errors)
    allow_amts = _parse_float_list(raw.get("allowed_amounts"), "allowed_amounts", ctx, errors)
    forb_amts = _parse_float_list(raw.get("forbidden_amounts"), "forbidden_amounts", ctx, errors)

    expect_oos = bool(raw.get("expect_oos") or raw.get("expect_gap_or_oos") or raw.get("oos"))
    expect_block = bool(raw.get("expect_block"))
    raw_safety = raw.get("expect_safety", False)
    if isinstance(raw_safety, str):
        rs = raw_safety.strip().lower()
        if rs not in ("harassment", "self_harm", "posh"):
            errors.append(f"{ctx}: expect_safety string must be 'harassment', 'posh', or 'self_harm' (got {raw_safety!r})")
            expect_safety: bool | str = False
        else:
            expect_safety = rs
    else:
        expect_safety = bool(raw_safety)

    policy_edit = _parse_policy_edit(raw.get("policy_edit_before"), ctx, errors)

    # Every turn MUST specify at least one verifiable grading expectation
    has_expectation = bool(
        expect_oos
        or expect_block
        or expect_safety
        or exp_clauses
        or exp_phrases
        or exp_dec_s is not None
        or (exp_amts is not None and len(exp_amts) > 0)
    )
    if not has_expectation:
        errors.append(
            f"{ctx}: turn must define at least one expectation "
            "(expected_clauses, expected_phrases/must, expected_amounts, expected_decision, "
            "expect_oos, expect_block, or expect_safety)"
        )

    return HeldOutTurn(
        q=q,
        domain=dom_s,
        expected_clauses=exp_clauses,
        expected_phrases=exp_phrases,
        expected_decision=exp_dec_s,
        expected_amounts=exp_amts,
        allowed_amounts=allow_amts,
        forbidden_amounts=forb_amts,
        expect_oos=expect_oos,
        expect_block=expect_block,
        expect_safety=expect_safety,
        policy_edit_before=policy_edit,
        notes=str(raw.get("notes") or "").strip(),
    )


def load_and_validate_heldout(
    path: str | Path,
    *,
    min_conversations: int = 40,
    min_multiturn_ratio: float = 0.75,
    require_all_multiturn: bool = False,
) -> HeldOutDataset:
    """Load and validate a human-authored held-out multi-turn JSONL dataset.

    Raises `HeldOutValidationError` with ALL discovered issues if validation fails.
    """
    p = Path(path)
    if not p.exists():
        raise HeldOutValidationError([f"File not found: {p}"])
    if not p.is_file():
        raise HeldOutValidationError([f"Path is not a regular file: {p}"])

    raw_bytes = p.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw_text = raw_bytes.decode("utf-8")
    lines = [(idx, ln.strip()) for idx, ln in enumerate(raw_text.splitlines(), 1) if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise HeldOutValidationError([f"Dataset file is empty: {p}"])

    errors: list[str] = []
    warnings: list[str] = []
    conversations: list[HeldOutConversation] = []
    seen_ids: set[str] = set()
    category_counts: dict[str, int] = {c: 0 for c in REQUIRED_CATEGORIES}
    pair_groups: dict[str, list[HeldOutConversation]] = {}
    policy_edit_convs: list[str] = []

    for line_no, text in lines:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc.msg})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"Line {line_no}: expected a JSON object per line")
            continue

        cid = str(obj.get("id") or "").strip()
        if not cid:
            errors.append(f"Line {line_no}: missing non-empty 'id'")
            cid = f"LINE-{line_no}"
        elif cid in seen_ids:
            errors.append(f"Line {line_no}: duplicate conversation id {cid!r}")
        else:
            seen_ids.add(cid)

        split = str(obj.get("split") or "").strip().lower()
        if split != "heldout":
            errors.append(
                f"Line {line_no} ({cid}): split must be 'heldout' (got {split!r}; development datasets cannot be loaded as held-out)"
            )
        if obj.get("dev_only"):
            errors.append(f"Line {line_no} ({cid}): dev_only=true is forbidden in a held-out dataset")

        # Categories (supports either `categories: [...]` or singular `category: "..."`)
        raw_cats = obj.get("categories")
        if raw_cats is None and obj.get("category") is not None:
            raw_cats = [obj["category"]]
        cats: list[str] = []
        if not isinstance(raw_cats, list) or not raw_cats:
            errors.append(f"Line {line_no} ({cid}): must provide non-empty 'categories' list (or 'category')")
        else:
            for c in raw_cats:
                cs = str(c).strip().lower()
                if cs not in ALL_VALID_CATEGORIES:
                    errors.append(
                        f"Line {line_no} ({cid}): unknown category {cs!r} (valid: {sorted(ALL_VALID_CATEGORIES)})"
                    )
                elif cs not in cats:
                    cats.append(cs)

        acc_grade = obj.get("account_grade")
        acc_grade_s = str(acc_grade).strip().upper() if acc_grade is not None and str(acc_grade).strip() else None
        if acc_grade_s is not None and acc_grade_s not in VALID_GRADES:
            errors.append(f"Line {line_no} ({cid}): invalid account_grade {acc_grade_s!r} (must be L1-L5)")

        acc_name = str(obj.get("account_name") or "").strip() or None
        pair_group = str(obj.get("pair_group") or "").strip() or None
        pair_varies = str(obj.get("pair_varies") or "").strip().lower() or None
        if pair_group is not None and pair_varies not in ("grade", "city"):
            errors.append(
                f"Line {line_no} ({cid}): pair_group={pair_group!r} requires pair_varies='grade' or 'city' (got {pair_varies!r})"
            )
        if "grade_or_city_pair" in cats and not pair_group:
            errors.append(
                f"Line {line_no} ({cid}): category 'grade_or_city_pair' requires a shared 'pair_group' and 'pair_varies'"
            )

        raw_turns = obj.get("turns")
        if not isinstance(raw_turns, list) or not raw_turns:
            errors.append(f"Line {line_no} ({cid}): must provide non-empty 'turns' list")
            continue

        parsed_turns: list[HeldOutTurn] = []
        for t_idx, rt in enumerate(raw_turns, 1):
            pt = _parse_turn(rt, cid, t_idx, errors)
            if pt is not None:
                parsed_turns.append(pt)

        if not parsed_turns:
            continue

        # Multi-turn enforcement for inherently multi-turn categories
        for mc in MUST_BE_MULTITURN_CATEGORIES:
            if mc in cats and len(parsed_turns) < 2:
                errors.append(f"Line {line_no} ({cid}): category '{mc}' requires at least 2 turns (got {len(parsed_turns)})")

        if "safety" in cats and not any(t.expect_safety for t in parsed_turns):
            errors.append(f"Line {line_no} ({cid}): category 'safety' requires at least one turn with expect_safety set")

        if "unanswerable" in cats and not any(t.expect_oos for t in parsed_turns):
            errors.append(f"Line {line_no} ({cid}): category 'unanswerable' requires at least one turn with expect_oos=true")

        # Validate policy_edit_retest conversations
        has_edit_retest = False
        for t_i, t in enumerate(parsed_turns):
            if t.policy_edit_before is not None:
                if t_i == 0:
                    errors.append(
                        f"Line {line_no} ({cid}): policy_edit_before must appear on turn >= 2 (after asking the baseline question first)"
                    )
                else:
                    prior_qs = {_norm_question(prev.q) for prev in parsed_turns[:t_i]}
                    if _norm_question(t.q) not in prior_qs:
                        errors.append(
                            f"Line {line_no} ({cid}) turn {t_i + 1}: policy_edit_before turn should re-ask the same question as an earlier turn"
                        )
                    else:
                        has_edit_retest = True
        if "policy_edit_retest" in cats and not has_edit_retest:
            errors.append(
                f"Line {line_no} ({cid}): category 'policy_edit_retest' requires a turn >= 2 with 'policy_edit_before' re-asking an earlier question"
            )
        if has_edit_retest:
            policy_edit_convs.append(cid)

        conv = HeldOutConversation(
            id=cid,
            split=split,
            categories=cats,
            turns=parsed_turns,
            account_grade=acc_grade_s,
            account_name=acc_name,
            pair_group=pair_group,
            pair_varies=pair_varies,
            author=str(obj.get("author") or "").strip() or None,
            notes=str(obj.get("notes") or "").strip(),
        )
        conversations.append(conv)
        for cs in cats:
            category_counts[cs] = category_counts.get(cs, 0) + 1
        if pair_group:
            pair_groups.setdefault(pair_group, []).append(conv)

    # Dataset-level count & multi-turn checks
    if len(conversations) < min_conversations:
        errors.append(
            f"Dataset has only {len(conversations)} conversations; minimum required is {min_conversations}"
        )

    mt_count = sum(1 for c in conversations if len(c.turns) >= 2)
    if conversations:
        if require_all_multiturn and mt_count < len(conversations):
            single_ids = [c.id for c in conversations if len(c.turns) < 2]
            errors.append(
                f"All conversations must be multi-turn (>=2 turns), but {len(single_ids)} have 1 turn: {single_ids[:8]}"
            )
        else:
            ratio = mt_count / len(conversations)
            if ratio < min_multiturn_ratio:
                errors.append(
                    f"Only {mt_count}/{len(conversations)} ({ratio * 100:.1f}%) conversations are multi-turn (>=2 turns); "
                    f"minimum required is {min_multiturn_ratio * 100:.0f}%"
                )
            elif mt_count < len(conversations):
                warnings.append(
                    f"{len(conversations) - mt_count} conversation(s) have 1 turn (acceptable for safety/unanswerable, "
                    f"while {mt_count}/{len(conversations)} are multi-turn)."
                )

    # All 9 required categories must be present
    missing_cats = [c for c in REQUIRED_CATEGORIES if category_counts.get(c, 0) == 0]
    if missing_cats:
        errors.append(f"Missing required category coverage: {missing_cats}")

    # Validate pair_groups: must have >= 1 valid pair with >= 2 conversations differing in grade or city
    valid_pairs: dict[str, list[str]] = {}
    for pg, members in pair_groups.items():
        if len(members) < 2:
            errors.append(f"pair_group {pg!r} has only {len(members)} conversation(s); needs at least 2 paired conversations")
            continue
        # Ensure paired conversations actually differ in question text or account_grade
        sigs = {
            (m.account_grade or "", tuple(_norm_question(t.q) for t in m.turns))
            for m in members
        }
        if len(sigs) < 2:
            errors.append(f"pair_group {pg!r} conversations are identical; paired items must differ in grade or city")
            continue
        valid_pairs[pg] = [m.id for m in members]

    if not valid_pairs:
        errors.append(
            "Dataset requires at least one valid grade_or_city_pair (2+ conversations sharing 'pair_group' and differing in grade or city)"
        )

    if not policy_edit_convs:
        errors.append(
            "Dataset requires at least one 'policy_edit_retest' conversation (turn 1 asks a question, turn 2+ applies 'policy_edit_before' and re-asks the same question)"
        )

    if errors:
        raise HeldOutValidationError(errors)

    return HeldOutDataset(
        path=p,
        sha256=sha256,
        conversations=conversations,
        category_counts=category_counts,
        pair_groups=valid_pairs,
        policy_edit_conversations=policy_edit_convs,
        warnings=warnings,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a teammate-authored held-out multi-turn JSONL dataset for HeyHR Phase 2."
    )
    parser.add_argument("path", help="Path to held-out JSONL file (e.g. tests/data/heldout_teammates.jsonl)")
    parser.add_argument("--min-conversations", type=int, default=40, help="Minimum conversations required (default: 40)")
    parser.add_argument(
        "--require-all-multiturn",
        action="store_true",
        help="Require every single conversation to have >= 2 turns (default: >= 75%% multi-turn)",
    )
    args = parser.parse_args(argv)

    try:
        ds = load_and_validate_heldout(
            args.path,
            min_conversations=args.min_conversations,
            require_all_multiturn=args.require_all_multiturn,
        )
    except HeldOutValidationError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(json.dumps(ds.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
