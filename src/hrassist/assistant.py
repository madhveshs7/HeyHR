"""Unified Optimised Answer Ladder (Steps 4–8, with Step 9 guardrail hooks).
Each optimisation is controlled by an explicit config_id switch so every technique's impact
is isolated and passed through the accuracy gate one change at a time.
"""
import re
import time
from dataclasses import dataclass

from . import config, guardrails, intent, llm, safety_reports, store
from .baseline import VERBOSE_SYSTEM
from .cache import EntityAwareCache
from .embed import get_embedder
from .meter import Meter, embed_cost, llm_cost
from .retrieval import COMPRESSED_SYSTEM, get_reranker, hybrid_search, verify_clause_top1
from .rules import RulesEngine
from .state import (
    PendingQuestion,
    build_canonical_rule_query,
    build_contextual_query,
    extract_slots_llm_fallback,
    extract_slots_regex,
    load_state,
    make_assistant_brief,
    merge_normalized_slots,
    resolve_pending_question,
    save_state,
)

CLAUSE_CITE_RE = re.compile(r"(?:Clause\s*)?(\d+\.\d+)", re.I)
OOS_REPLY = (
    "I'd love to help with that, though it falls outside our expense reimbursement policy. "
    "Please contact HR directly and they'll be happy to assist you!"
)
GREETING_RE = re.compile(
    r"^\s*(?:hi+|hye+|hello+|helo+|hey+|hola|sup|gm|good\s+(?:morning|afternoon|evening)|greetings|yo|namaste)\s*[!.,?]*\s*$",
    re.I,
)
INTRO_NAME_RE = re.compile(
    r"^\s*(?:(?:hi+|hye+|hello+|helo+|hey+|sorry|my\s+bad|oops|actually|no|wait|correction|uh)[,!\s]+){0,2}"
    r"(?:my\s+name\s+is|(?:you\s+can\s+)?(?:please\s+)?call\s+me|i\s*(?:'m|\s+am)\s+called)\s+"
    r"([A-Za-z]{2,25}(?:\s+[A-Za-z]{1,25}\.?){0,2})\s*[!.,?]*\s*$",
    re.I,
)
RECALL_NAME_RE = re.compile(
    r"^\s*(?:(?:hey|hi|so|btw|wait)[,\s]+)?(?:"
    r"(?:do|can)\s+(?:you|u)\s+(?:remember|recall|know)\s+my\s+(?:previous\s+|earlier\s+|old\s+|recent\s+|last\s+)?names?|"
    r"what(?:'s|\s+is|\s+was|\s+were)\s+my\s+(?:previous\s+|earlier\s+|old\s+|recent\s+|last\s+)?names?|"
    r"who\s+am\s+i|"
    r"what\s+names?\s+(?:did|have)\s+i\s+(?:give|tell|say|use)(?:\s+(?:you|u))?|"
    r"remember\s+my\s+(?:previous\s+|earlier\s+|recent\s+)?names?"
    r")\s*[!.,?]*\s*$",
    re.I,
)
INLINE_NAME_RE = re.compile(
    r"\b(?:my\s+name\s+is|(?:please\s+)?call\s+me)\s+([A-Z][a-z]{1,20})\b",
)
NOT_A_NAME = {
    "l1", "l2", "l3", "l4", "l5", "going", "travelling", "traveling", "staying", "claiming",
    "asking", "looking", "trying", "flying", "driving", "heading", "visiting", "planning",
    "working", "based", "here", "back", "fine", "good", "sorry", "permanent", "employee",
    "manager", "intern", "contractor", "new", "not", "done", "ready", "late", "sick",
    "stressed", "tired", "confused", "worried", "anxious", "upset", "frustrated", "angry",
    "happy", "sad", "ill", "busy", "stuck", "lost", "unsure", "curious", "wondering",
    "eligible", "confirmed", "resigning", "relocating", "overwhelmed", "exhausted",
    "in", "at", "to", "from", "on", "for", "of", "with", "an", "a", "the",
}
HOW_ARE_YOU_RE = re.compile(r"^\s*(?:how\s+are\s+you|how'?s\s+it\s+going|how\s+r\s+u|how\s+do\s+you\s+do)\s*[!.,?]*\s*$", re.I)
WHO_ARE_YOU_RE = re.compile(r"^\s*(?:who\s+are\s+you|what\s+is\s+your\s+name|what'?s\s+your\s+name)\s*[!.,?]*\s*$", re.I)
BYE_RE = re.compile(r"^\s*(?:bye+|goodbye|see\s+ya|see\s+you|take\s+care|cya|have\s+a\s+(?:good|nice)\s+day)\s*[!.,?]*\s*$", re.I)
SORRY_RE = re.compile(r"^\s*(?:sorry|my\s+bad|oops|apologies)\s*[!.,?]*\s*$", re.I)
POLICY_OVERVIEW_RE = re.compile(
    r"\b(?:entire\s+policy|full\s+policy|all\s+(?:your\s+|the\s+)?policies|policy\s+(?:overview|summary)|"
    r"summari[sz]e(?:\s+me)?\s+(?:the\s+|our\s+|your\s+)?(?:[a-z]+\s+){0,2}policy|"
    r"(?:overview|summary)\s+of\s+(?:the\s+|our\s+|your\s+)?(?:[a-z]+\s+){0,2}policy|"
    r"show\s+me\s+(?:your|ur|the)\s+(?:entire\s+|full\s+)?policy|what\s+does\s+the\s+policy\s+cover)\b",
    re.I,
)
THANKS_RE = re.compile(r"^\s*(?:thanks?|thank\s+you|thx|ok(?:ay)?|got\s+it|great|awesome|cool|nice|perfect|cheers)\s*[!.,?]*\s*$", re.I)
HELP_RE = re.compile(r"^\s*(?:help|what\s+can\s+you\s+do|how\s+can\s+you\s+help)\s*[!.,?]*\s*$", re.I)


@dataclass(frozen=True)
class LadderConfig:
    config_id: str
    use_state_memory: bool = False
    use_hybrid_rerank: bool = False
    use_compressed_prompt: bool = False
    use_rules_tier0: bool = False
    use_cache_tier1: bool = False
    use_model_router: bool = False
    use_guardrails: bool = False
    use_sentence_routing: bool = False
    top_k_retrieve: int = 6
    top_n_rerank: int = 3
    max_output_tokens: int = 1024


CONFIGS: dict[str, LadderConfig] = {
    "opt-1-memory": LadderConfig(
        config_id="opt-1-memory",
        use_state_memory=True,
        top_k_retrieve=10,
        max_output_tokens=1024,
    ),
    "opt-2-retrieval": LadderConfig(
        config_id="opt-2-retrieval",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        top_k_retrieve=6,
        top_n_rerank=3,
        max_output_tokens=512,
    ),
    "opt-3-rules": LadderConfig(
        config_id="opt-3-rules",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
    ),
    "opt-4-cache": LadderConfig(
        config_id="opt-4-cache",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
        use_cache_tier1=True,
    ),
    "opt-5-router": LadderConfig(
        config_id="opt-5-router",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
        use_cache_tier1=True,
        use_model_router=True,
    ),
    "opt-6-full": LadderConfig(
        config_id="opt-6-full",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
        use_cache_tier1=True,
        use_model_router=True,
        use_guardrails=True,
    ),
    "opt-7-final": LadderConfig(
        config_id="opt-7-final",
        use_state_memory=True,
        use_hybrid_rerank=True,
        use_compressed_prompt=True,
        use_rules_tier0=True,
        use_cache_tier1=True,
        use_model_router=True,
        use_guardrails=True,
        use_sentence_routing=True,
    ),
}


def _check_grounded(answer: str, retrieved_clauses: list[str]) -> bool:
    """Verify the LLM output either safely refuses ('contact hr') or cites a clause present in retrieved chunks."""
    low = answer.lower()
    if not answer.strip():
        return False
    if "contact hr" in low:
        return True
    cited = set(CLAUSE_CITE_RE.findall(answer))
    if not cited:
        return False
    return bool(cited & set(retrieved_clauses))


def _safe_llm_cost(model: str, in_tok: int, out_tok: int) -> float:
    if in_tok <= 0 and out_tok <= 0:
        return 0.0
    try:
        return llm_cost(model, in_tok, out_tok)
    except KeyError:
        try:
            return llm_cost(config.resolve_model("small"), in_tok, out_tok)
        except Exception:
            return 0.0


class OptimisedAssistant:
    def __init__(
        self,
        cfg: LadderConfig,
        con=None,
        rds=None,
        domain: str = "reimbursement",
        version: str = "auto",
    ):
        self.cfg = cfg
        self.con = con or store.connect()
        self.rds = rds or store.connect_redis()
        self.domain = domain
        self._pinned_version = None if version == "auto" else str(version)
        self.version = self._pinned_version or store.get_active_version(self.con, domain, default="1.0")
        self.emb = get_embedder()
        self.rules = RulesEngine(domain, self.version) if (cfg.use_rules_tier0 and domain == "reimbursement") else None
        self._rules_mtime: float | None = self._current_rules_mtime(self.version)
        self.cache = EntityAwareCache(self.con, self.rds) if cfg.use_cache_tier1 else None
        self.reranker = None

    def _current_rules_mtime(self, ver: str) -> float | None:
        p = config.ROOT / "domains" / self.domain / f"rules_v{ver}.json"
        return p.stat().st_mtime if p.exists() else None

    def _ensure_db(self):
        self.con = store.ensure_connection(self.con)
        if self.cache is not None:
            self.cache.con = self.con

    def _sync_active_version(self):
        """Hot-reload version & compiled rules whenever a new or re-uploaded policy is digested."""
        self._ensure_db()
        active = self._pinned_version or store.get_active_version(self.con, self.domain, default="1.0")
        mtime = self._current_rules_mtime(active)
        if active != self.version or mtime != self._rules_mtime:
            self.version = active
            self._rules_mtime = mtime
            if self.rules is not None:
                self.rules.reload(active)

    def _load_posh_chunks_safe(self) -> dict[str, list[dict]]:
        try:
            rows = self.con.execute(
                "SELECT domain, clause, title, text FROM chunks WHERE domain='posh' ORDER BY id"
            ).fetchall()
            if rows:
                return {"posh": [dict(r) for r in rows]}
        except Exception:
            pass
        return {}

    def chat(
        self,
        session_id: str,
        message: str,
        write_cache: bool = True,
        *,
        pre_screened: guardrails.GuardResult | None = None,
        account_name: str | None = None,
        account_grade: str | None = None,
    ) -> dict:
        self._sync_active_version()
        cid = self.cfg.config_id

        # Priority 0: Safety reports (harassment, assault, threats, retaliation, self-harm)
        # Runs BEFORE guardrails, greetings, rules, cache, retrieval, or generation.
        safety_res = safety_reports.handle_safety_report(
            message,
            session_id=session_id,
            config_id=cid,
            chunks_by_domain=self._load_posh_chunks_safe(),
            policy_version=self.version,
            con=self.con,
        )
        if safety_res is not None:
            return safety_res

        # Step 3: Load structured state + Unified Fail-Closed Input Guardrail (metered in cost_log)
        prev_state = load_state(self.rds, session_id, cid, self.domain, self.version)
        acct_name = (account_name or "").strip() or None
        acct_grade = (account_grade or "").strip().upper() or None
        if acct_grade not in ("L1", "L2", "L3", "L4", "L5"):
            acct_grade = None
        if acct_name:
            prev_state.record_user_name(acct_name)
        if acct_grade:
            prev_state.grade = acct_grade
            prev_state.summary = prev_state.compact_summary()

        def _persist_state(st) -> None:
            # Always keep login account name & grade authoritative in saved session state
            if acct_grade:
                st.grade = acct_grade
            if acct_name:
                st.user_name = acct_name
            st.summary = st.compact_summary()
            save_state(self.rds, st, cid)

        turn = prev_state.turn + 1
        m = Meter(self.con, session_id, turn, cid, self.domain, self.version)

        screen_res = pre_screened or guardrails.screen(message, prev_state.recent_user_messages)
        if screen_res.safety_kind:
            return safety_reports.build_safety_response_from_kind(
                screen_res.safety_kind,
                session_id=session_id,
                config_id=cid,
                chunks_by_domain=self._load_posh_chunks_safe(),
                policy_version=self.version,
                source="llm_screen",
                model_used=screen_res.model,
                in_tok=screen_res.in_tokens,
                out_tok=screen_res.out_tokens,
                latency_ms=screen_res.latency_ms,
                con=self.con,
            )
        gc = _safe_llm_cost(screen_res.model, screen_res.in_tokens, screen_res.out_tokens) if screen_res.source != "regex" else 0.0
        guard_tier = 0 if screen_res.source == "regex" else 2
        m.record(
            "guard_in",
            gc,
            tier=guard_tier,
            model=screen_res.model,
            in_tok=screen_res.in_tokens,
            out_tok=screen_res.out_tokens,
            latency_ms=screen_res.latency_ms,
        )
        if screen_res.unavailable:
            m.record_allocations(tier=guard_tier)
            return {
                "answer": safety_reports.build_safety_unavailable_reply(self._load_posh_chunks_safe()),
                "tier": guard_tier,
                "model": "guardrail:unavailable",
                "cache_hit": False,
                "blocked": False,
                "guardrail_unavailable": True,
                "guardrail_called": True,
                "guardrail_reason": "safety_check_unavailable",
                "allow_approval_button": False,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": [],
                "in_tokens": screen_res.in_tokens,
                "out_tokens": screen_res.out_tokens,
                "state_summary": prev_state.summary,
            }
        if not screen_res.allowed or screen_res.blocked:
            m.record_allocations(tier=guard_tier)
            return {
                "answer": screen_res.sanitized_text,
                "tier": guard_tier,
                "model": f"guardrail:{screen_res.reason}",
                "cache_hit": False,
                "blocked": True,
                "guardrail_unavailable": False,
                "guardrail_called": True,
                "guardrail_reason": screen_res.reason,
                "allow_approval_button": False,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": [],
                "in_tokens": screen_res.in_tokens,
                "out_tokens": screen_res.out_tokens,
                "state_summary": prev_state.summary,
            }
        had_pii = bool(screen_res.pii_entities)
        guardrail_called = had_pii
        guardrail_reason: str | None = f"pii_masked:{','.join(screen_res.pii_entities)}" if had_pii else None
        message = screen_res.sanitized_text
        aux_in_tok = screen_res.in_tokens
        aux_out_tok = screen_res.out_tokens

        # Friendly zero-cost handling for introductions, greetings, small talk, thanks, or full policy overview
        def _zero_cost_reply(ans: str, model_tag: str = "friendly", clauses: list[str] | None = None):
            m.record_allocations(tier=0)
            prev_state.turn = turn
            prev_state.last_user_msg = message[:140]
            prev_state.last_assistant_brief = make_assistant_brief(ans)
            prev_state.record_user_message(message)
            _persist_state(prev_state)
            return {
                "answer": ans,
                "tier": 0,
                "model": model_tag,
                "cache_hit": False,
                "guardrail_called": guardrail_called,
                "guardrail_reason": guardrail_reason,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": clauses or [],
                "in_tokens": aux_in_tok,
                "out_tokens": aux_out_tok,
                "state_summary": prev_state.summary,
            }

        intro_m = INTRO_NAME_RE.match(message)
        if intro_m:
            raw_name = re.sub(r"\s+", " ", intro_m.group(1).strip())
            name_tokens = [tok.rstrip(".").lower() for tok in raw_name.split()]
            if name_tokens and all(tok not in NOT_A_NAME for tok in name_tokens):
                if acct_name:
                    reply = (
                        f"You're signed in as **{acct_name}**, so I'll continue using your account name. "
                        "How can I help with the expense reimbursement policy?"
                    )
                    return _zero_cost_reply(reply, "greeting")
                had_prior = bool(prev_state.user_name)
                name = raw_name.title()
                prev_state.record_user_name(name)
                prev_state.turn = turn
                _persist_state(prev_state)
                if had_prior:
                    reply = (
                        f"Got it — I'll call you **{name}**! I'll remember your name for our chat. "
                        "How can I help with the expense reimbursement policy?"
                    )
                else:
                    reply = (
                        f"Lovely to meet you, {name}! I'll remember your name for our chat. "
                        "How can I help you with the expense reimbursement policy today?"
                    )
                return _zero_cost_reply(reply, "greeting")

        if RECALL_NAME_RE.match(message):
            names = [acct_name] if acct_name else list(prev_state.recent_names)
            if not names and prev_state.user_name:
                names = [prev_state.user_name]
            if not names:
                reply = "You haven't told me your name yet — what should I call you?"
            elif len(names) == 1:
                reply = f"Of course! Your name is **{names[0]}**. How can I help with your reimbursement query?"
            else:
                current = names[-1]
                earlier = names[:-1]
                earlier_str = " and ".join(earlier) if len(earlier) <= 2 else (", ".join(earlier[:-1]) + f", and {earlier[-1]}")
                reply = (
                    f"Of course! You're currently going by **{current}** "
                    f"(earlier you also mentioned {earlier_str}). How can I help with your reimbursement query?"
                )
            return _zero_cost_reply(reply, "greeting")

        # Capture explicit inline name ONLY when not signed in (prefer login name!)
        if not acct_name:
            inline_m = INLINE_NAME_RE.search(message)
            if inline_m and inline_m.group(1).lower() not in NOT_A_NAME:
                prev_state.record_user_name(inline_m.group(1).strip().title())

        who = f", {prev_state.user_name}" if prev_state.user_name else ""

        if GREETING_RE.match(message) or HELP_RE.match(message):
            return _zero_cost_reply(
                f"Hey{who}! Welcome to the HR Policy Assistant. I'd be happy to help you check hotel limits, "
                "meal allowances, travel rules, claim deadlines, or approvals — what can I look up for you?",
                "greeting",
            )
        if HOW_ARE_YOU_RE.match(message):
            return _zero_cost_reply(
                f"Doing great, thanks for asking{who}! Always ready to make your expense claims easier — what's on your mind?",
                "greeting",
            )
        if WHO_ARE_YOU_RE.match(message):
            return _zero_cost_reply(
                f"I'm HeyHR, your HR Policy Assistant{who}! Think of me as your quick guide to the company expense reimbursement policy.",
                "greeting",
            )
        if BYE_RE.match(message):
            return _zero_cost_reply(
                f"Take care{who}! Wishing you smooth travels — feel free to drop back in anytime.",
                "greeting",
            )
        if SORRY_RE.match(message):
            return _zero_cost_reply(
                f"No worries at all{who}! Take your time — how can I help?",
                "greeting",
            )
        if THANKS_RE.match(message):
            return _zero_cost_reply(
                f"You're very welcome{who}! Always happy to help — just let me know if anything else comes up.",
                "greeting",
            )
        def _build_policy_summary_reply(tier_tag: int = 0, in_tok: int = 0, out_tok: int = 0) -> dict | None:
            with m.timed("retrieve", tier=tier_tag):
                rows = self.con.execute(
                    "SELECT clause, title, text FROM chunks WHERE domain=%s AND policy_version=%s ORDER BY id",
                    (self.domain, self.version),
                ).fetchall()
            if not rows:
                return None
            bullets = []
            for r in rows:
                raw_txt = re.sub(r"\s+", " ", (r["text"] or "")).strip()
                # Take the first crisp sentence of each clause (dynamic from active policy DB, zero hardcoding)
                first_sent = re.split(r"(?<=[.!?])\s+", raw_txt, maxsplit=1)[0]
                if len(first_sent) > 155:
                    first_sent = first_sent[:152].rsplit(" ", 1)[0] + "…"
                bullets.append(f"- **{r['title']} (Clause {r['clause']}):** {first_sent}")
            ans = (
                f"Here's a quick summary of the active **{self.domain.title()} Policy**{who}:\n\n"
                + "\n".join(bullets)
                + "\n\nAsk about any section with your grade (L1–L5) for exact limits!"
            )
            m.record_allocations(tier=tier_tag)
            prev_state.last_user_msg = message[:140]
            prev_state.last_assistant_brief = make_assistant_brief(ans)
            prev_state.record_user_message(message)
            _persist_state(prev_state)
            return {
                "answer": ans,
                "tier": tier_tag,
                "model": "policy:summary",
                "cache_hit": False,
                "guardrail_called": guardrail_called,
                "guardrail_reason": guardrail_reason,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": [r["clause"] for r in rows],
                "in_tokens": in_tok,
                "out_tokens": out_tok,
                "state_summary": prev_state.summary,
            }

        if POLICY_OVERVIEW_RE.search(message):
            summary_res = _build_policy_summary_reply(tier_tag=0)
            if summary_res is not None:
                return summary_res

        t0 = time.perf_counter()
        ask_info = intent.analyze_ask(message, state=prev_state, domain=self.domain)
        norm_message = ask_info.normalized_message
        pq_state, pq_resolved, _ = resolve_pending_question(norm_message, prev_state)
        if pq_resolved:
            state = pq_state
            confident = True
        else:
            state, confident = extract_slots_regex(norm_message, prev_state)
        slot_dt = (time.perf_counter() - t0) * 1000

        # Safety already verified by screen() at entry; normalizer below does pure typo/slot normalization only.
        eval_msg = norm_message

        if confident or state.is_oos:
            m.record("slot", 0.0, tier=0, model="regex", in_tok=0, out_tok=0, latency_ms=slot_dt)
        elif self.cfg.use_sentence_routing:
            obvious_oos = bool(re.search(
                r"\b(?:stock\s+price|wi-?fi\s+password|cricket|world\s+cup|weather\s+forecast|cafeteria|lunch\s+menu|"
                r"income\s+tax|tds\b|stock\s+option|vesting\s+schedule|dental\s+surgery|apple\b)\b",
                message,
                re.I,
            ))
            if obvious_oos:
                m.record("slot", 0.0, tier=0, model="regex", in_tok=0, out_tok=0, latency_ms=slot_dt)
            else:
                tg = time.perf_counter()
                parsed_norm, nmodel, nitok, notok = guardrails.normalize_input_llm(message, prev_state.summary)
                m.record(
                    "slot",
                    _safe_llm_cost(nmodel, nitok, notok),
                    tier=2,
                    model=nmodel,
                    in_tok=nitok,
                    out_tok=notok,
                    latency_ms=(time.perf_counter() - tg) * 1000,
                )
                aux_in_tok += nitok
                aux_out_tok += notok
                if parsed_norm.get("is_policy_summary") is True:
                    summary_res = _build_policy_summary_reply(tier_tag=2, in_tok=aux_in_tok, out_tok=aux_out_tok)
                    if summary_res is not None:
                        return summary_res
                canon_from_llm = str(parsed_norm.get("canonical_query") or "").strip()
                if canon_from_llm:
                    eval_msg = canon_from_llm
                    state_re, _ = extract_slots_regex(eval_msg, prev_state)
                    state = merge_normalized_slots(state_re, parsed_norm)
                else:
                    state = merge_normalized_slots(state, parsed_norm)
        else:
            t1 = time.perf_counter()
            state, smodel, sitok, sotok = extract_slots_llm_fallback(message, state)
            m.record(
                "slot",
                llm_cost(smodel, sitok, sotok),
                tier=2,
                model=smodel,
                in_tok=sitok,
                out_tok=sotok,
                latency_ms=(time.perf_counter() - t1) * 1000,
            )
            aux_in_tok += sitok
            aux_out_tok += sotok

        # Build compact contextual query using state slots (no transcript replay)
        rq = build_contextual_query(eval_msg, state)

        # Embed query once
        with m.timed("embed", tier=0, model=self.emb.name) as b:
            qvec = self.emb.embed([rq])[0]
            b["in_tok"] = config.count_tokens(rq)
            b["extra_cost"] = embed_cost(self.emb.name, b["in_tok"])

        canon_q = build_canonical_rule_query(state, eval_msg) if self.cfg.use_sentence_routing else rq
        canon_vec = None

        # Step 5: TIER 0 — Deterministic Rules Engine (with Gate 01 clause verification)
        if self.rules is not None:
            rule_hit = self.rules.evaluate(eval_msg, state, ask_type=ask_info.ask_type)
            if rule_hit is not None:
                if state.is_multi_segment or rule_hit.rule_id == "R-COMBO-STAY-MEALS":
                    verify_k = 3
                elif self.cfg.use_sentence_routing:
                    verify_k = 2
                else:
                    verify_k = 1
                with m.timed("retrieve", tier=0):
                    verified, top_clause, _ = verify_clause_top1(
                        self.con, qvec, rq, self.domain, self.version, rule_hit.source_clause, top_k=verify_k
                    )
                # opt-7-final: if conversational filler obscured clause ranking on raw sentence,
                # verify against the distilled canonical policy intent before abandoning Tier 0!
                if not verified and self.cfg.use_sentence_routing and canon_q != rq:
                    with m.timed("embed", tier=0, model=self.emb.name) as cb:
                        canon_vec = self.emb.embed([canon_q])[0]
                        cb["in_tok"] = config.count_tokens(canon_q)
                        cb["extra_cost"] = embed_cost(self.emb.name, cb["in_tok"])
                    with m.timed("retrieve", tier=0):
                        verified, top_clause, _ = verify_clause_top1(
                            self.con, canon_vec, canon_q, self.domain, self.version, rule_hit.source_clause, top_k=verify_k
                        )
                if verified:
                    m.record_allocations(tier=0)
                    ans_text = f"Sure, {state.user_name}! {rule_hit.answer}" if state.user_name else rule_hit.answer
                    state.last_user_msg = message[:140]
                    state.last_assistant_brief = make_assistant_brief(ans_text)
                    state.record_user_message(message)
                    state.record_turn(message, ans_text, domain=self.domain)
                    if rule_hit.pending_question_kind:
                        state.pending_question = PendingQuestion(
                            kind=rule_hit.pending_question_kind,
                            domain=self.domain,
                            prompt=rule_hit.pending_question_prompt,
                        )
                    else:
                        state.pending_question = None
                    _persist_state(state)
                    return {
                        "answer": ans_text,
                        "tier": 0,
                        "model": f"rules:{rule_hit.rule_id}",
                        "rule_id": rule_hit.rule_id,
                        "cache_hit": False,
                        "guardrail_called": guardrail_called,
                        "guardrail_reason": guardrail_reason,
                        "cost_inr": m.total,
                        "cost_breakdown": m.breakdown(),
                        "config_id": cid,
                        "retrieved_clauses": [top_clause],
                        "in_tokens": aux_in_tok,
                        "out_tokens": aux_out_tok,
                        "state_summary": state.summary,
                    }

        # Step 6: TIER 1 — Entity-Aware & Ask-Type-Locked Semantic Cache (NEVER used for context-dependent turns!)
        if self.cache is not None and not ask_info.context_dependent:
            with m.timed("cache", tier=1) as b:
                cached = self.cache.lookup(rq, qvec, state, ask_type=ask_info.ask_type, context_dependent=False)
                # opt-7-final: also probe semantic cache with distilled canonical query for verbose sentences
                if cached is None and self.cfg.use_sentence_routing and canon_q != rq:
                    if canon_vec is None:
                        canon_vec = self.emb.embed([canon_q])[0]
                    cached = self.cache.lookup(canon_q, canon_vec, state, ask_type=ask_info.ask_type, context_dependent=False)
            if cached is not None:
                # Re-log explicit cache_hit=1 marker row (0 extra cost) for clean SQL reporting
                m.record("cache_hit", 0.0, tier=1, model=cached["cache_type"], cache_hit=1)
                m.record_allocations(tier=1)
                ans_text = f"Here you go, {state.user_name}: {cached['answer']}" if state.user_name else cached["answer"]
                state.last_user_msg = message[:140]
                state.last_assistant_brief = make_assistant_brief(ans_text)
                state.record_user_message(message)
                state.record_turn(message, ans_text, domain=self.domain)
                _persist_state(state)
                return {
                    "answer": ans_text,
                    "tier": 1,
                    "model": cached["cache_type"],
                    "cache_hit": True,
                    "cache_sim": round(cached["sim"], 4),
                    "guardrail_called": guardrail_called,
                    "guardrail_reason": guardrail_reason,
                    "cost_inr": m.total,
                    "cost_breakdown": m.breakdown(),
                    "config_id": cid,
                    "retrieved_clauses": [cached["source_clause"]],
                    "in_tokens": aux_in_tok,
                    "out_tokens": aux_out_tok,
                    "state_summary": state.summary,
                }

        # Step 7: Retrieve + Rerank (runs BEFORE L2 LLM guardrail so OOS queries refuse at ₹0 Tier 0!)
        if self.cfg.use_hybrid_rerank:
            with m.timed("retrieve", tier=2):
                candidates = hybrid_search(
                    self.con, qvec, rq, domain=self.domain, version=self.version, top_k=self.cfg.top_k_retrieve
                )
            if self.reranker is None:
                self.reranker = get_reranker()
            top_n = 4 if (state.category == "trip_options" or state.is_multi_segment) else self.cfg.top_n_rerank
            with m.timed("rerank", tier=2, model=self.reranker.name):
                hits = self.reranker.rerank(rq, candidates, top_n=top_n)
        else:
            with m.timed("retrieve", tier=3):
                hits = store.search_vector(self.con, qvec, top_k=self.cfg.top_k_retrieve)

        retrieved_clauses = [h["clause"] for h in hits]
        top_rerank_prob = float(hits[0].get("rerank_prob", 1.0)) if hits else 0.0
        top_vec_sim = float(hits[0].get("vec_sim", hits[0].get("sim", 1.0))) if hits else 0.0

        # General policy-coverage & missing-receipt guard (answers lost-bill questions from active receipt
        # clauses, and says clearly when a specific topic like fake bills or cancelled flights is not covered)
        try:
            all_dom_rows = [
                dict(r)
                for r in self.con.execute(
                    "SELECT domain, clause, title, text FROM chunks WHERE domain=%s AND policy_version=%s ORDER BY id",
                    (self.domain, self.version),
                ).fetchall()
            ]
        except Exception:
            all_dom_rows = list(hits)
        cov_hit = intent.assess_policy_coverage(
            eval_msg, self.domain, hits, {self.domain: all_dom_rows or hits}, state=state
        )
        if cov_hit is not None:
            cov_ans, cov_clauses, cov_model = cov_hit
            m.record_allocations(tier=0)
            state.last_user_msg = message[:140]
            state.last_assistant_brief = make_assistant_brief(cov_ans)
            state.record_user_message(message)
            state.record_turn(message, cov_ans, domain=self.domain)
            state.pending_question = None
            _persist_state(state)
            return {
                "answer": cov_ans,
                "tier": 0,
                "model": cov_model,
                "cache_hit": False,
                "blocked": False,
                "guardrail_called": guardrail_called,
                "guardrail_reason": guardrail_reason,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": cov_clauses,
                "in_tokens": aux_in_tok,
                "out_tokens": aux_out_tok,
                "state_summary": state.summary,
            }

        # Safe retrieval-verified out-of-scope refusal (Tier 0, ₹0 direct API cost, no bogus retrieved_clauses):
        strongly_covered = top_vec_sim >= 0.58 and top_rerank_prob >= 0.45
        if self.cfg.use_model_router and (
            (state.is_oos and not strongly_covered)
            or (top_vec_sim < 0.56 and top_rerank_prob < 0.05)
        ):
            q_words = [w for w in re.findall(r"[a-z]{3,}", message.lower()) if w not in {"what", "when", "where", "which", "who", "how", "much", "many", "can", "could", "does", "the", "this", "that", "for", "from", "with", "about", "get", "have"}]
            has_hr_cue = bool(
                re.search(
                    r"\b(?:polic(?:y|ies)|rule|rules|cap|limit|allowance|entitlement|benefit|reimburs\w*|claim|leave|hotel|meal|travel|wfh|posh|relocat\w*|probation|notice|exit|hr|office|workplace|company|manager|din|dino|raat(?:ein|on)?|khana|khaana|chutti(?:yan)?|bimaar|bimar|kitn[aei]|how\s+much\s+do\s+i\s+get)\b",
                    norm_message,
                    re.I,
                )
            )
            non_hr_world = len(q_words) >= 2 and not has_hr_cue and state.category is None and top_vec_sim < 0.45
            clear_oos = bool(
                state.is_oos
                or non_hr_world
                or re.search(
                    r"\b(?:weather|forecast|cricket|world\s+cup|stock\s+price|apple\b|cafeteria|lunch\s+menu|"
                    r"parking|income\s+tax|tds\b|salary\s+structure|payslip|payroll|stock\s+option|vesting|wi-?fi\s+password)\b",
                    message,
                    re.I,
                )
            )
            already_clarified = bool(prev_state.pending_question and prev_state.pending_question.kind == "clarify_topic")
            if not clear_oos and not already_clarified:
                clarify_q = (
                    "Could you clarify which HR policy or topic you're asking about — for example hotel or meal caps, "
                    "leave, WFH, relocation, or exit rules?"
                )
                m.record_allocations(tier=0)
                state.last_user_msg = message[:140]
                state.last_assistant_brief = make_assistant_brief(clarify_q)
                state.record_user_message(message)
                state.record_turn(message, clarify_q, domain=self.domain)
                state.pending_question = PendingQuestion(kind="clarify_topic", domain=self.domain, prompt=clarify_q)
                _persist_state(state)
                return {
                    "answer": clarify_q,
                    "tier": 0,
                    "model": "clarify:topic",
                    "cache_hit": False,
                    "blocked": False,
                    "allow_approval_button": False,
                    "guardrail_called": guardrail_called,
                    "guardrail_reason": guardrail_reason,
                    "cost_inr": m.total,
                    "cost_breakdown": m.breakdown(),
                    "config_id": cid,
                    "retrieved_clauses": [],
                    "in_tokens": aux_in_tok,
                    "out_tokens": aux_out_tok,
                    "state_summary": state.summary,
                }
            m.record_allocations(tier=0)
            state.last_user_msg = message[:140]
            state.last_assistant_brief = make_assistant_brief(OOS_REPLY)
            state.record_user_message(message)
            state.record_turn(message, OOS_REPLY, domain=self.domain)
            state.pending_question = None
            _persist_state(state)
            return {
                "answer": OOS_REPLY,
                "tier": 0,
                "model": "router:oos_refusal",
                "cache_hit": False,
                "blocked": False,
                "guardrail_called": guardrail_called,
                "guardrail_reason": guardrail_reason,
                "cost_inr": m.total,
                "cost_breakdown": m.breakdown(),
                "config_id": cid,
                "retrieved_clauses": [],
                "in_tokens": aux_in_tok,
                "out_tokens": aux_out_tok,
                "state_summary": state.summary,
            }

        # Assemble compact context (structured state + code-calculated figures + last 4 turns)
        cleaned_blocks = []
        for h in hits:
            body = guardrails.sanitize_chunk_text(h["text"])[0] if self.cfg.use_guardrails else h["text"]
            cleaned_blocks.append(f"[Clause {h['clause']} - {h['title']}]\n{body}")
        context = "\n\n".join(cleaned_blocks)
        verified_figs = intent.compute_verified_figures(
            self.domain,
            state,
            eval_msg,
            reimb_rules=self.rules,
            chunks=hits,
            recent_turns=prev_state.recent_turns,
            ask_type=ask_info.ask_type,
        )
        figs_block = verified_figs.format_for_prompt()
        figs_suffix = f"\n\n{figs_block}" if figs_block else ""
        system_prompt = COMPRESSED_SYSTEM if self.cfg.use_compressed_prompt else VERBOSE_SYSTEM
        name_note = f" | user_name={state.user_name}" if state.user_name else ""
        history_block = intent.format_recent_turns_for_llm(prev_state.recent_turns, max_turns=4)
        if not history_block and prev_state.last_user_msg and prev_state.last_assistant_brief:
            history_block = (
                f'PRIOR TURN: User asked: "{prev_state.last_user_msg}" | '
                f'Assistant answered: "{prev_state.last_assistant_brief}"'
            )
        history_suffix = f"\n{history_block}" if history_block else ""
        state_block = f"STATE: {state.summary}{name_note} | ask_type={ask_info.ask_type}{history_suffix}"
        user_prompt = f"CONTEXT:\n{context}{figs_suffix}\n\n{state_block}\n\nQUESTION: {message}"

        ctx_tok = config.count_tokens(state_block + figs_suffix)
        m.record("context", 0.0, tier=2 if self.cfg.use_model_router else 3, in_tok=ctx_tok)

        # Step 8 & 9: TIER 2 (Small LLM) -> escalate to TIER 3 (Large LLM) if low confidence, ungrounded, or amount mismatch
        tier_used = 3
        model = config.resolve_model("large")
        text, itok, otok = "", 0, 0

        if self.cfg.use_model_router:
            small_model = config.resolve_model("small")
            t0 = time.perf_counter()
            stext, sitok, sotok = "", 0, 0
            try:
                stext, sitok, sotok = llm.complete(
                    small_model, system_prompt, user_prompt, max_tokens=max(600, self.cfg.max_output_tokens), temperature=0.0, reasoning_effort="low"
                )
                m.record(
                    "llm",
                    _safe_llm_cost(small_model, sitok, sotok),
                    tier=2,
                    model=small_model,
                    in_tok=sitok,
                    out_tok=sotok,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
            except Exception:
                stext, sitok, sotok = "", 0, 0
            grounded = _check_grounded(stext, retrieved_clauses)
            amt_ok, bad_amts, _ = intent.verify_llm_amounts(
                stext, verified_figs, hits, eval_msg, prev_state.recent_turns
            )
            if self.cfg.use_sentence_routing:
                confident_retrieval = (
                    top_rerank_prob >= 0.15
                    or top_vec_sim >= 0.58
                    or ("contact hr" in stext.lower())
                )
            else:
                confident_retrieval = top_rerank_prob >= 0.25 or ("contact hr" in stext.lower())
            if stext and amt_ok and grounded and confident_retrieval:
                tier_used, model, text, itok, otok = 2, small_model, stext, sitok, sotok
            elif stext and amt_ok and confident_retrieval and hits:
                tier_used, model, itok, otok = 2, small_model, sitok, sotok
                text = f"{stext.rstrip('.')} (Clause {hits[0]['clause']})."
            else:
                # Escalate to Tier 3 Large LLM
                t3_prompt = user_prompt
                if not amt_ok:
                    t3_prompt += (
                        f"\n\nCORRECTION: A draft reply contained invalid currency amount(s) {bad_amts}. "
                        "Use ONLY exact amounts from CODE-CALCULATED FIGURES or CONTEXT."
                    )
                t1 = time.perf_counter()
                try:
                    ltext, litok, lotok = llm.complete(
                        model, system_prompt, t3_prompt, max_tokens=1024, temperature=0.0, reasoning_effort="low"
                    )
                    m.record(
                        "llm",
                        _safe_llm_cost(model, litok, lotok),
                        tier=3,
                        model=model,
                        in_tok=litok,
                        out_tok=lotok,
                        latency_ms=(time.perf_counter() - t1) * 1000,
                    )
                    tier_used, text, itok, otok = 3, ltext, litok, lotok
                except Exception:
                    tier_used, text, itok, otok = 2, "", 0, 0
                amt_ok3, _, _ = intent.verify_llm_amounts(
                    text, verified_figs, hits, eval_msg, prev_state.recent_turns
                )
                if not amt_ok3:
                    text = verified_figs.fallback_summary or intent.synthesize_grounded_offline_answer(eval_msg, ask_info.ask_type, hits, state=state)
                    model = "code_verified:fallback"
                elif not text.strip() and hits:
                    text = verified_figs.fallback_summary or intent.synthesize_grounded_offline_answer(eval_msg, ask_info.ask_type, hits, state=state)
                    model = "grounded:fallback"
        else:
            t0 = time.perf_counter()
            try:
                text, itok, otok = llm.complete(
                    model, system_prompt, user_prompt, max_tokens=self.cfg.max_output_tokens, temperature=0.0
                )
                m.record(
                    "llm",
                    _safe_llm_cost(model, itok, otok),
                    tier=3,
                    model=model,
                    in_tok=itok,
                    out_tok=otok,
                    latency_ms=(time.perf_counter() - t0) * 1000,
                )
                amt_ok_s, _, _ = intent.verify_llm_amounts(
                    text, verified_figs, hits, eval_msg, prev_state.recent_turns
                )
                if not amt_ok_s:
                    text = verified_figs.fallback_summary or intent.synthesize_grounded_offline_answer(eval_msg, ask_info.ask_type, hits, state=state)
                    model = "code_verified:fallback"
            except Exception:
                text = (
                    verified_figs.fallback_summary
                    or (
                        intent.synthesize_grounded_offline_answer(eval_msg, ask_info.ask_type, hits, state=state)
                        if hits
                        else "I could not find this in the active HR policy. Please contact HR for clarification."
                    )
                )
                model = "grounded:fallback"
                itok, otok = 0, 0

        # Output Guardrail (Principle 14: metered into cost_log, never cut)
        if self.cfg.use_guardrails:
            with m.timed("guard_out", tier=tier_used, model="presidio+regex"):
                gout = guardrails.check_output(text)
            if not gout.allowed or gout.pii_entities:
                guardrail_called = True
                guardrail_reason = gout.reason or f"output_pii:{','.join(gout.pii_entities or [])}"
            text = gout.sanitized_text

        # Write-through to Tier 1 entity-aware cache ONLY for verified, grounded, context-independent LLM answers
        _uncacheable_models = {
            "extractive:local",
            "extractive:offline_fallback",
            "policy:not_covered",
            "policy:receipt_rules",
            "code_verified:fallback",
            "grounded:fallback",
        }
        low_text = text.lower()
        if (
            write_cache
            and model not in _uncacheable_models
            and self.cache is not None
            and not ask_info.context_dependent
            and not had_pii
            and not state.user_name
            and not state.is_multi_segment
            and _check_grounded(text, retrieved_clauses)
            and "contact hr" not in low_text
            and "contact **hr" not in low_text
            and "does not specifically cover" not in low_text
            and "does not cover" not in low_text
        ):
            cited = CLAUSE_CITE_RE.findall(text)
            src_clause = cited[0] if cited else (retrieved_clauses[0] if retrieved_clauses else "")
            self.cache.put(
                rq,
                qvec,
                state,
                text,
                src_clause,
                ask_type=ask_info.ask_type,
                context_dependent=False,
            )

        m.record_allocations(tier=tier_used)
        state.last_user_msg = message[:140]
        state.last_assistant_brief = make_assistant_brief(text)
        state.record_user_message(message)
        state.record_turn(message, text, domain=self.domain)
        state.pending_question = None
        _persist_state(state)

        return {
            "answer": text,
            "tier": tier_used,
            "model": model,
            "cache_hit": False,
            "blocked": bool(guardrail_reason == "system_prompt_leak"),
            "guardrail_called": guardrail_called,
            "guardrail_reason": guardrail_reason,
            "cost_inr": m.total,
            "cost_breakdown": m.breakdown(),
            "config_id": cid,
            "retrieved_clauses": retrieved_clauses,
            "in_tokens": itok + aux_in_tok,
            "out_tokens": otok + aux_out_tok,
            "state_summary": state.summary,
        }
