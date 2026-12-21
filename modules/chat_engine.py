"""
chat_engine.py — Online version.
Primary: Google Gemini API (free tier, user's own key).
Fallback: Data-driven rule engine — works without any AI key.
"""

import pandas as pd
import numpy as np
import re
import warnings
warnings.filterwarnings("ignore")

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


# ── Gemini ────────────────────────────────────────────────────────────────────

def _call_gemini(prompt: str, api_key: str) -> str:
    if not GEMINI_AVAILABLE or not api_key:
        return ""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(
            prompt,
            generation_config={"temperature": 0.1, "max_output_tokens": 512},
        )
        return response.text.strip()
    except Exception:
        return ""


def _build_prompt(question: str, data_context: str, history: list) -> str:
    history_text = ""
    if history:
        history_text = "\nPrevious Q&A:\n"
        for turn in history[-3:]:
            history_text += f"Q: {turn['user']}\nA: {turn['assistant'][:300]}\n"

    return f"""You are a data analyst assistant. Answer the user's question using only the data shown below.

{data_context}
{history_text}
User question: {question}

Rules:
- Answer ONLY from the numbers in the data above. Never invent figures.
- Use plain English. No jargon. No statistics terms.
- Be specific — name actual values, actual names from the data.
- If asked for top N, give exactly N results.
- If the data does not contain enough information to answer, say so clearly.
- Keep the answer concise and direct (under 200 words).
- Format numbers: use Cr for crores (1Cr=10M), L for lakhs (1L=100K), comma separators for thousands."""


# ── Number formatting ──────────────────────────────────────────────────────────

def _fmt(val) -> str:
    if val is None:
        return "N/A"
    try:
        val = float(val)
    except (TypeError, ValueError):
        return str(val)
    if np.isnan(val):
        return "N/A"
    if val == 0:
        return "0"
    neg = val < 0
    v = abs(val)
    if v >= 1e7:   s = f"{v/1e7:.2f} Cr"
    elif v >= 1e5: s = f"{v/1e5:.2f} L"
    elif v >= 1e3: s = f"{v:,.0f}"
    elif v == int(v): s = f"{int(v):,}"
    else:          s = f"{v:.2f}"
    return f"-{s}" if neg else s


def _extract_n(question: str, default: int = 5) -> int:
    q = question.lower()
    for pat in [r'\btop\s+(\d+)\b', r'\bbottom\s+(\d+)\b', r'\bbest\s+(\d+)\b',
                r'\bworst\s+(\d+)\b', r'\bfirst\s+(\d+)\b', r'\bshow\s+(\d+)\b',
                r'\bgive\s+me\s+(\d+)\b', r'\blist\s+(\d+)\b']:
        m = re.search(pat, q)
        if m:
            n = int(m.group(1))
            if 1 <= n <= 100:
                return n
    return default


def _find_metric(question: str, df: pd.DataFrame, profile: dict) -> str:
    q = question.lower()
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns
                if not str(c).startswith('_') and profile.get("col_roles", {}).get(c) != 'id']
    for col in num_cols:
        if str(col).lower() in q or str(col).lower().replace("_", " ") in q:
            return col
    main = profile.get("main_metric")
    if main and main in df.columns:
        return main
    if num_cols:
        return max(num_cols, key=lambda c: abs(df[c].sum()))
    return None


def _find_dimension(question: str, df: pd.DataFrame, profile: dict) -> str:
    q = question.lower()
    q_words = set(re.findall(r'\b\w+\b', q))
    q_normalized = q.replace('channels', 'channel').replace('retailers', 'retailer').replace('clusters', 'cluster')
    q_words_norm = {w.rstrip('s') for w in q_words}

    dims = profile.get("dimensions", [])
    dims = [d for d in dims if d in df.columns and len(str(d)) > 2]

    # 1. Longest phrase match
    phrase_matches = {}
    for col in dims:
        col_l = str(col).lower().replace("_", " ")
        col_words = col_l.split()
        best_len = 0
        for i in range(len(col_words)):
            for j in range(i + 1, len(col_words) + 1):
                phrase = " ".join(col_words[i:j])
                phrase_norm = phrase.rstrip('s')
                if (phrase in q or phrase_norm in q_normalized) and len(phrase) > best_len:
                    best_len = len(phrase)
        if best_len >= 5:
            phrase_matches[col] = best_len
    if phrase_matches:
        return max(phrase_matches, key=phrase_matches.get)

    # 2. Business synonyms
    SYNONYMS = {
        'product': ['product', 'item', 'sku', 'pac', 'brand', 'model', 'article', 'material', 'goods'],
        'region':  ['region', 'zone', 'area', 'territory', 'state', 'city', 'location', 'geography'],
        'channel': ['channel', 'trade', 'mode', 'platform', 'medium', 'route'],
        'person':  ['bde', 'asm', 'rsm', 'tsm', 'rep', 'agent', 'employee', 'salesperson', 'name'],
        'customer':['customer', 'client', 'account', 'buyer', 'retailer', 'distributor', 'outlet'],
        'cluster': ['cluster', 'segment', 'group', 'category', 'tier'],
    }
    for user_term, col_keywords in SYNONYMS.items():
        if user_term in q_words or user_term in q_words_norm:
            for col in dims:
                if any(kw in str(col).lower() for kw in col_keywords):
                    return col

    # 3. Word overlap scoring
    scores = {}
    for col in dims:
        col_l = str(col).lower()
        col_words_set = set(re.findall(r'\b\w+\b', col_l))
        scores[col] = len(q_words & col_words_set)
        for qw in q_words:
            if len(qw) >= 4 and qw in col_l:
                scores[col] += 3
        try:
            for val in df[col].dropna().astype(str).unique()[:30]:
                if val.lower() in q:
                    scores[col] += 10
        except Exception:
            pass

    if scores:
        best = max(scores, key=scores.get)
        if scores[best] > 0:
            top_score = scores[best]
            tied = [d for d, s in scores.items() if s == top_score]
            if len(tied) > 1:
                tied.sort(key=lambda d: df[d].nunique())
                return tied[0]
            return best

    if dims:
        good = [d for d in dims if 2 <= df[d].nunique() <= 50]
        return good[0] if good else dims[0]
    return None


def _detect_intent(question: str) -> str:
    q = question.lower()
    if re.search(r'\b(grew|grown|growing fastest|fastest growing|most growth|biggest increase|most improved)\b', q): return "growth"
    if re.search(r'\b(declined|falling|dropped|biggest drop|worst decline)\b', q): return "decline"
    if re.search(r'\b(target|achievement|goal|quota|budget|hit target|missed|vs target|against target)\b', q): return "target"
    if re.search(r'\b(top|best|highest|leading|most|number 1|number one|#1|rank)\b', q): return "top"
    if re.search(r'\b(bottom|worst|lowest|least|lagging|poorest|weakest)\b', q): return "bottom"
    if re.search(r'\b(trend|over time|monthly|yearly|quarterly|weekly|trajectory)\b', q): return "trend"
    if re.search(r'\b(compare|vs|versus|difference|gap|between|side by side)\b', q): return "compare"
    if re.search(r'\b(breakdown|split|distribution|share|percentage|composition)\b', q): return "breakdown"
    if re.search(r'\b(total|sum|overall|how much|how many|grand total)\b', q): return "total"
    if re.search(r'\b(average|avg|mean|typical|normally|per record)\b', q): return "average"
    if re.search(r'\b(growth|increase|change|improved|month|year)\b', q): return "trend"
    return "summary"


# ── Rule-based answer functions ───────────────────────────────────────────────

def _top_bottom(df, metric, dim, n, direction) -> str:
    ascending = direction == "bottom"
    label = "Bottom" if direction == "bottom" else "Top"
    metric_label = str(metric).replace("_", " ").title()
    if dim is None:
        series = df[metric].dropna().sort_values(ascending=ascending)
        lines = [f"**{label} {n} values in {metric_label}:**\n"]
        for i, (_, val) in enumerate(series.head(n).items(), 1):
            lines.append(f"{i}. {_fmt(val)}")
        return "\n".join(lines)
    dim_label = str(dim).replace("_", " ").title()
    grouped = df.groupby(dim)[metric].sum().sort_values(ascending=ascending)
    total = grouped.sum()
    actual_n = min(n, len(grouped))
    lines = [f"**{label} {actual_n} {dim_label}s by {metric_label}:**\n"]
    for i, (name, val) in enumerate(grouped.head(actual_n).items(), 1):
        pct = val / total * 100 if total > 0 else 0
        lines.append(f"{i}. **{name}** — {_fmt(val)} ({pct:.1f}% of total)")
    if len(grouped) > actual_n:
        rest_val = grouped.iloc[actual_n:].sum()
        rest_pct = rest_val / total * 100 if total > 0 else 0
        lines.append(f"\nOther {len(grouped)-actual_n} {dim_label}s: {_fmt(rest_val)} ({rest_pct:.1f}%)")
    return "\n".join(lines)


def _trend(df, metric, profile) -> str:
    metric_label = str(metric).replace("_", " ").title()
    date_col = profile.get("date_col")
    if not date_col or date_col not in df.columns:
        return "No time/date column found. Cannot show a trend without a time dimension."
    try:
        df_t = df[[date_col, metric]].copy()
        df_t[date_col] = pd.to_datetime(df_t[date_col], errors="coerce")
        df_t = df_t.dropna().sort_values(date_col)
        date_range = (df_t[date_col].max() - df_t[date_col].min()).days
        df_t["_p"] = df_t[date_col].dt.to_period("M" if date_range > 180 else "W" if date_range > 30 else "D").astype(str)
        grouped = df_t.groupby("_p")[metric].sum()
        lines = [f"**{'Monthly' if date_range > 180 else 'Weekly'} {metric_label}:**\n"]
        for period, val in grouped.tail(12).items():
            lines.append(f"  {period}: {_fmt(val)}")
        if len(grouped) >= 2:
            first, last = float(grouped.iloc[0]), float(grouped.iloc[-1])
            pct = (last - first) / abs(first) * 100 if first != 0 else 0
            icon = "📈" if pct >= 0 else "📉"
            lines.append(f"\n{icon} Overall **{'up' if pct>=0 else 'down'} {abs(pct):.1f}%** from {grouped.index[0]} to {grouped.index[-1]}")
            lines.append(f"Best: **{grouped.idxmax()}** ({_fmt(grouped.max())})")
            lines.append(f"Weakest: **{grouped.idxmin()}** ({_fmt(grouped.min())})")
        return "\n".join(lines)
    except Exception as e:
        return f"Could not compute trend: {e}"


def _compare(df, metric, dim) -> str:
    if dim is None:
        return "Please specify what to compare by (e.g. 'compare by region')."
    metric_label = str(metric).replace("_", " ").title()
    dim_label = str(dim).replace("_", " ").title()
    grouped = df.groupby(dim)[metric].sum().sort_values(ascending=False)
    total = grouped.sum()
    max_val = grouped.max()
    lines = [f"**{metric_label} by {dim_label}:**\n"]
    for name, val in grouped.items():
        pct = val / total * 100 if total > 0 else 0
        bar = "▓" * int((val/max_val)*20) + "░" * (20 - int((val/max_val)*20)) if max_val > 0 else "░" * 20
        lines.append(f"**{name}**: {_fmt(val)} ({pct:.1f}%)  `{bar}`")
    if len(grouped) >= 2:
        gap = float(grouped.iloc[0]) - float(grouped.iloc[-1])
        lines.append(f"\n**{grouped.index[0]}** leads **{grouped.index[-1]}** by {_fmt(gap)}")
    return "\n".join(lines)


def _total(df, metric, dim) -> str:
    metric_label = str(metric).replace("_", " ").title()
    total = df[metric].sum()
    lines = [f"**Total {metric_label}: {_fmt(total)}**", f"Across {df[metric].count():,} records."]
    if dim:
        grouped = df.groupby(dim)[metric].sum().sort_values(ascending=False)
        lines.append(f"\nBreakdown by {str(dim).replace('_',' ').title()}:")
        for name, val in grouped.head(5).items():
            pct = val / total * 100 if total > 0 else 0
            lines.append(f"  - **{name}**: {_fmt(val)} ({pct:.1f}%)")
    return "\n".join(lines)


def _average(df, metric, dim) -> str:
    metric_label = str(metric).replace("_", " ").title()
    lines = [f"**Average {metric_label}: {_fmt(df[metric].mean())}**",
             f"Median: {_fmt(df[metric].median())}"]
    if dim:
        grouped = df.groupby(dim)[metric].mean().sort_values(ascending=False)
        lines.append(f"\nAverage by {str(dim).replace('_',' ').title()}:")
        for name, val in grouped.head(7).items():
            lines.append(f"  - **{name}**: {_fmt(val)}")
    return "\n".join(lines)


def _breakdown(df, metric, dim) -> str:
    if dim is None:
        return "Please specify which column to break down by."
    grouped = df.groupby(dim)[metric].sum().sort_values(ascending=False)
    total = grouped.sum()
    metric_label = str(metric).replace("_", " ").title()
    dim_label = str(dim).replace("_", " ").title()
    lines = [f"**{metric_label} breakdown by {dim_label}:**\n"]
    for name, val in grouped.items():
        pct = val / total * 100 if total > 0 else 0
        lines.append(f"- **{name}**: {_fmt(val)} — {pct:.1f}%")
    return "\n".join(lines)


def _growth(df, metric, dim, profile) -> str:
    date_col = profile.get("date_col")
    metric_label = str(metric).replace("_", " ").title()
    if not date_col or date_col not in df.columns:
        return _top_bottom(df, metric, dim, 5, "top")
    try:
        df_t = df.copy()
        df_t[date_col] = pd.to_datetime(df_t[date_col], errors="coerce")
        df_t = df_t.dropna(subset=[date_col])
        df_t["_p"] = df_t[date_col].dt.to_period("M")
        periods = sorted(df_t["_p"].unique())
        if len(periods) < 2:
            return _trend(df, metric, profile)
        p1, p2 = periods[-2], periods[-1]
        if dim and dim in df_t.columns:
            g1 = df_t[df_t["_p"] == p1].groupby(dim)[metric].sum()
            g2 = df_t[df_t["_p"] == p2].groupby(dim)[metric].sum()
            common = g1.index.intersection(g2.index)
            if len(common) == 0:
                return _trend(df, metric, profile)
            changes = ((g2[common] - g1[common]) / g1[common].abs() * 100).sort_values(ascending=False)
            dim_label = str(dim).replace("_", " ").title()
            lines = [f"**Growth in {metric_label} by {dim_label} ({p1} → {p2}):**\n"]
            for name, chg in changes.items():
                icon = "📈" if chg >= 0 else "📉"
                lines.append(f"{icon} **{name}**: {chg:+.1f}% ({_fmt(g1.get(name,0))} → {_fmt(g2.get(name,0))})")
            return "\n".join(lines)
        else:
            t1 = float(df_t[df_t["_p"] == p1][metric].sum())
            t2 = float(df_t[df_t["_p"] == p2][metric].sum())
            chg = (t2 - t1) / abs(t1) * 100 if t1 != 0 else 0
            return f"{'📈' if chg>=0 else '📉'} **{metric_label}** went from {_fmt(t1)} ({p1}) to {_fmt(t2)} ({p2}): **{chg:+.1f}%**"
    except Exception as e:
        return f"Could not compute growth: {e}"


def _target_check(df, metric, profile) -> str:
    target_col = None
    for col in df.select_dtypes(include=[np.number]).columns:
        if any(w in str(col).lower() for w in ['target', 'budget', 'goal', 'quota', 'plan', 'forecast']):
            target_col = col
            break
    if target_col is None:
        return "No target or budget column found in this dataset."
    actual_col = profile.get("main_metric", metric)
    paired = df[[actual_col, target_col]].dropna()
    if len(paired) == 0:
        return "No data found for target comparison."
    total_actual = float(paired[actual_col].sum())
    total_target = float(paired[target_col].sum())
    achievement = total_actual / total_target * 100 if total_target > 0 else 0
    gap = total_target - total_actual
    above = int((paired[actual_col] >= paired[target_col]).sum())
    lines = [f"**Target Achievement:**\n",
             f"Actual: **{_fmt(total_actual)}**",
             f"Target: **{_fmt(total_target)}**",
             f"Achievement: **{achievement:.1f}%**"]
    lines.append(f"Gap to close: **{_fmt(gap)}**" if gap > 0 else f"Exceeded target by: **{_fmt(abs(gap))}** ✅")
    lines.append(f"\n{above:,} of {len(paired):,} records ({above/len(paired)*100:.0f}%) met or exceeded target.")
    return "\n".join(lines)


def _summary(df, metric, dim, profile) -> str:
    metric_label = str(metric).replace("_", " ").title()
    lines = [f"**{metric_label} summary:**",
             f"- Total: {_fmt(df[metric].sum())}",
             f"- Average: {_fmt(df[metric].mean())}",
             f"- Min: {_fmt(df[metric].min())} | Max: {_fmt(df[metric].max())}",
             f"- Records: {df[metric].count():,}"]
    if dim:
        grouped = df.groupby(dim)[metric].sum().sort_values(ascending=False)
        dim_label = str(dim).replace("_", " ").title()
        lines.append(f"\nTop {dim_label}: **{grouped.index[0]}** ({_fmt(grouped.iloc[0])})")
    return "\n".join(lines)


# ── Main entry point ──────────────────────────────────────────────────────────

def answer_question(question: str, df: pd.DataFrame, profile: dict,
                    history: list, api_key: str = "") -> str:
    if not question.strip():
        return "Please type a question about your data."

    # Try Gemini first
    if api_key and GEMINI_AVAILABLE:
        from modules.profiler import build_data_context
        context = build_data_context(df, profile)
        prompt = _build_prompt(question, context, history)
        ai_answer = _call_gemini(prompt, api_key)
        if ai_answer and len(ai_answer) > 20:
            return ai_answer

    # Rule-based fallback
    intent = _detect_intent(question)
    n = _extract_n(question)
    metric = _find_metric(question, df, profile)
    dim = _find_dimension(question, df, profile)

    if metric is None:
        return "No numeric column found to analyse. Please check your file has columns with numbers."

    try:
        if intent == "top":          return _top_bottom(df, metric, dim, n, "top")
        elif intent == "bottom":     return _top_bottom(df, metric, dim, n, "bottom")
        elif intent == "trend":      return _trend(df, metric, profile)
        elif intent == "compare":    return _compare(df, metric, dim)
        elif intent == "target":     return _target_check(df, metric, profile)
        elif intent == "total":      return _total(df, metric, dim)
        elif intent == "average":    return _average(df, metric, dim)
        elif intent == "breakdown":  return _breakdown(df, metric, dim)
        elif intent in ("growth", "decline"): return _growth(df, metric, dim, profile)
        else:                        return _summary(df, metric, dim, profile)
    except Exception as e:
        return f"I ran into an issue: {e}. Try rephrasing your question."
