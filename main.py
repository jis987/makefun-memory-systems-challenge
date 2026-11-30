#!/usr/bin/env python3
"""Memory retrieval entry: eligibility filter + weighted BM25 + alias-aware matching.

Reads one case (/input/<id>.in or argv[1]), writes ranked evidence ids to
/output/<id>.out (or argv[2]). Standard library only, deterministic.
Scoring: BM25 over content + canonical name + aliases (name/alias tokens
weighted x3), whole-alias phrase bonus, prefix and trigram-fuzzy matching for
typos/abbreviations. An event is a "strong" match when a query term hits its
name/aliases (exact, prefix or close fuzzy) or two distinct query terms hit
it at all; strong matches need a lower score to answer, weak single-token
content matches need a higher one. Otherwise the answer is [].
"""
import json, math, os, re, sys

STOP = set("""a an the is are was were be been being what whats what's how why when where which who whom
do does did have has had i me my mine you your yours he she it its we our they their this that these those
to of in on for with and or but not no as at by from about into over after before between through
should would could can may might will shall ought isn't aren't wasn't weren't don't doesn't didn't
please tell show give list find get know want need use using used""".split())

THRESH_STRONG = 2.0
THRESH_WEAK = 3.0
TWO_TERM = False
PREFIX_MAXDIFF = 3
FUZZY_MIN = 0.5
FUZZY_STRONG_MIN = 0.65

def tokens(text):
    if not text:
        return []
    out = []
    for word in re.findall(r'[A-Za-z0-9]+', str(text)):
        low = word.lower()
        parts = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', word).lower().split()
        for t in [low] + parts:
            if t not in STOP and t not in out:
                out.append(t)
    return out

def trigrams(s):
    s = '#' + s + '#'
    return set(s[i:i+3] for i in range(len(s) - 2))

def fuzzy_sim(a, b):
    ta, tb = trigrams(a), trigrams(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)

def eligible(ev, user, qscope):
    a = ev.get('attributes') or {}
    if ev.get('owner') != user:
        return False
    if a.get('epistemic_status') in ('superseded', 'archived'):
        return False
    if a.get('superseded_by'):
        return False
    if a.get('resolved_at'):
        return False
    if a.get('type') == 'open_question':
        return False
    if a.get('pinned'):
        return False
    sc = a.get('scope') or []
    if 'user:universal' in sc:
        return False
    if qscope and sc and not (set(sc) & set(qscope)):
        return False
    return True

def score_case(case):
    events = case.get('events') or []
    req = case.get('request') or {}
    query = (req.get('query') or '')
    user = req.get('user')
    qscope = req.get('scope') or []
    top_k = (req.get('budget') or {}).get('top_k') or 10
    q_toks = tokens(query)
    if not q_toks:
        return []
    elig = [e for e in events if eligible(e, user, qscope)]
    if not elig:
        return []
    docs = []
    for e in elig:
        a = e.get('attributes') or {}
        name = (a.get('canonical_name') or '').replace('_', ' ')
        alias_toks = []
        for al in (a.get('aliases') or []):
            alias_toks += tokens(al)
        content_toks = tokens(e.get('content') or '')
        name_toks = tokens(name)
        bag = content_toks + name_toks * 3 + alias_toks * 3
        docs.append({'e': e, 'bag': bag, 'ctoks': set(content_toks),
                     'ntoks': set(name_toks), 'atoks': set(alias_toks),
                     'ctoks_list': content_toks, 'ntoks_list': name_toks,
                     'atoks_list': alias_toks})
    N = len(docs)
    avg_len = sum(len(d['bag']) for d in docs) / max(N, 1)
    df = {}
    for d in docs:
        for t in set(d['bag']):
            df[t] = df.get(t, 0) + 1
    q_bigrams = set(zip(q_toks, q_toks[1:]))
    q_low = ' ' + query.lower() + ' '
    scored = []
    for d in docs:
        e = d['e']
        tf = {}
        for t in d['bag']:
            tf[t] = tf.get(t, 0) + 1
        dl = len(d['bag'])
        score = 0.0
        strong = False
        matched_terms = 0
        doc_tok_set = set(d['bag'])
        doc_text = ' ' + ' '.join(d['ctoks_list'] + d['ntoks_list'] + d['atoks_list']) + ' '
        name_alias_toks = d['ntoks'] | d['atoks']
        for qt in sorted(set(q_toks)):
            idf = math.log(1 + (N - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
            f = tf.get(qt, 0)
            if f:
                matched_terms += 1
                if qt in name_alias_toks:
                    strong = True
                score += idf * (f * 2.2) / (f + 1.2 * (1 - 0.75 + 0.75 * dl / max(avg_len, 1)))
            else:
                # prefix match (abbreviation / truncated term)
                pref = 0.0
                if len(qt) >= 4:
                    for dt in sorted(doc_tok_set):
                        if len(dt) >= 4 and abs(len(dt) - len(qt)) <= PREFIX_MAXDIFF and (dt.startswith(qt) or qt.startswith(dt)):
                            w = 1.0 if dt in name_alias_toks else 0.8
                            pref = max(pref, w * idf)
                            if dt in name_alias_toks:
                                strong = True
                if pref:
                    matched_terms += 1
                    score += pref
                else:
                    # trigram-fuzzy match (typos)
                    best, best_na = 0.0, False
                    for dt in sorted(doc_tok_set):
                        if abs(len(dt) - len(qt)) > 3:
                            continue
                        s = fuzzy_sim(qt, dt)
                        if s > best:
                            best, best_na = s, dt in name_alias_toks
                    if best >= FUZZY_MIN:
                        matched_terms += 1
                        score += (1.0 if best_na else 0.6) * idf * best
                        if best_na and best >= FUZZY_STRONG_MIN:
                            strong = True
        for b1, b2 in q_bigrams:
            if (' ' + b1 + ' ' + b2 + ' ') in doc_text:
                score += 2.0
        a = e.get('attributes') or {}
        for al in (a.get('aliases') or []):
            raw = re.sub(r'[^a-z0-9]+', ' ', str(al).lower()).strip()
            if raw and (' ' + raw + ' ') in q_low:
                score += 3.0
                strong = True
        if TWO_TERM and matched_terms >= 2:
            strong = True
        scored.append((score, strong, e['id']))
    scored.sort(key=lambda s: (-s[0], s[2]))
    if not scored:
        return []
    top_score, top_strong, _ = scored[0]
    thresh = THRESH_STRONG if top_strong else THRESH_WEAK
    if top_score >= thresh:
        return [i for _, _, i in scored[:top_k]]
    return []

def main():
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
    else:
        cand = []
        for base in ('/input', 'input'):
            if os.path.isdir(base):
                cand += [os.path.join(base, f) for f in sorted(os.listdir(base)) if f.endswith('.in')]
        if not cand:
            sys.exit(2)
        in_path = cand[0]
    with open(in_path, 'r', encoding='utf-8') as f:
        case = json.load(f)
    cid = os.path.splitext(os.path.basename(in_path))[0]
    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    else:
        out_dir = '/output' if os.path.isdir('/output') else 'output'
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, cid + '.out')
    result = score_case(case)
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(result))
    return 0

if __name__ == '__main__':
    sys.exit(main())
