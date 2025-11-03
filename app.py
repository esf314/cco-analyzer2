
import streamlit as st
import math
from typing import List, Dict, Tuple
import numpy as np

st.set_page_config(page_title="CCO Analyzer — V2.2", page_icon="🧭", layout="centered")

# -------------------------------
# DEFAULT PERMUTATION (safe remapped circle)
DEFAULT_PERM = [0, 13, 32, 5, 24, 17, 2, 29, 8, 21, 34, 3, 26, 11, 20, 7, 30, 15,
                4, 33, 10, 27, 12, 25, 6, 31, 16, 9, 28, 19, 14, 1, 18, 35, 22, 23, 36]

# -------------------------------
# CLUSTERS (organic sizes, neutral groups)
CLUSTERS = {
    "C1": [0, 1, 2, 3, 4],
    "C2": [5, 6, 7, 8, 9],
    "C3": [10, 11, 12, 13, 14],
    "C4": [15, 16, 17, 18, 19],
    "C5": [20, 21, 22, 23, 24],
    "C6": [25, 26, 27, 28],
    "C7": [29, 30, 31, 32],
    "C8": [33, 34, 35, 36],
}
CLUSTER_RING = ["C1","C2","C3","C4","C5","C6","C7","C8"]

def cluster_neighbors(cid: str) -> Tuple[str,str]:
    idx = CLUSTER_RING.index(cid)
    left = CLUSTER_RING[(idx-1) % len(CLUSTER_RING)]
    right = CLUSTER_RING[(idx+1) % len(CLUSTER_RING)]
    return left, right

def element_cluster(x: int) -> str:
    for cid, members in CLUSTERS.items():
        if x in members:
            return cid
    return "?"

def guide_of(cid: str) -> int:
    m = CLUSTERS[cid]
    return m[len(m)//2]

# -------------------------------
# ORBIT MODES
# -------------------------------
def make_circular_order(mode: str, custom_perm: list) -> list:
    if mode == "Sequencial":
        return list(range(37))
    # Remapeado
    if custom_perm and len(custom_perm) == 37 and sorted(custom_perm) == list(range(37)):
        return custom_perm
    return DEFAULT_PERM

def idx_in_circle(circle: list, x: int) -> int:
    return circle.index(x)

def orbitals(circle: list, center: int, k_each_side: int = 4) -> list:
    n = len(circle)
    ci = idx_in_circle(circle, center)
    res_left = [(ci - i) % n for i in range(1, k_each_side+1)]
    res_right = [(ci + i) % n for i in range(1, k_each_side+1)]
    left_vals = [circle[i] for i in reversed(res_left)]
    right_vals = [circle[i] for i in res_right]
    return left_vals + [center] + right_vals

# -------------------------------
# STATS
# -------------------------------
def recency_weights(n: int, half_life: int = 10) -> np.ndarray:
    if n <= 0:
        return np.array([])
    decay = math.log(2) / max(half_life,1)
    raw = np.array([math.exp(-decay*(n-1-i)) for i in range(n)])
    raw /= raw.sum() if raw.sum() > 0 else 1.0
    return raw

def z_score(actual: float, expected: float, std: float) -> float:
    if std <= 1e-9:
        return 0.0
    return (actual - expected) / std

def cluster_counts(seq: list) -> Dict[str,int]:
    d = {cid: 0 for cid in CLUSTERS}
    for x in seq:
        cid = element_cluster(x)
        if cid in d:
            d[cid] += 1
    return d

def neighbor_coherence(active_counts: Dict[str,int]) -> float:
    tot = 0.0
    pairs = 0
    for cid in CLUSTERS.keys():
        left,right = cluster_neighbors(cid)
        base = active_counts[cid]
        tot += 0.5*((active_counts[left]+active_counts[right])/2.0) + 0.5*base
        pairs += 1
    if pairs == 0:
        return 0.0
    maxc = max(active_counts.values()) if active_counts else 1
    denom = pairs * max(1,maxc)
    return min(1.0, tot/denom) if denom>0 else 0.0

def alt_pressure(seq: list) -> float:
    if len(seq) < 2:
        return 0.0
    changes = 0; total = 0
    prev = element_cluster(seq[0])
    for x in seq[1:]:
        cur = element_cluster(x)
        if cur != "?" and prev != "?":
            if cur != prev: changes += 1
            total += 1; prev = cur
    return changes/total if total>0 else 0.0

def sequence_pressure(seq: list) -> float:
    if len(seq) < 2:
        return 0.0
    stays = 0; total = 0
    prev = element_cluster(seq[0])
    for x in seq[1:]:
        cur = element_cluster(x)
        if cur != "?" and prev != "?":
            if cur == prev: stays += 1
            total += 1; prev = cur
    return stays/total if total>0 else 0.0

def expected_counts(n: int) -> Dict[str, float]:
    total = sum(len(v) for v in CLUSTERS.values())
    return {cid: n*(len(CLUSTERS[cid])/total) for cid in CLUSTERS}

def std_counts(n: int) -> Dict[str, float]:
    total = sum(len(v) for v in CLUSTERS.values())
    res = {}
    for cid in CLUSTERS:
        p = len(CLUSTERS[cid])/total
        var = n*p*(1-p)
        res[cid] = math.sqrt(max(var, 1e-9))
    return res

def pick_focal_cluster(seq: list, weights: np.ndarray) -> str:
    n = len(seq)
    if n == 0:
        return "C1"
    wcounts = {cid: 0.0 for cid in CLUSTERS}
    for i,x in enumerate(seq):
        cid = element_cluster(x)
        if cid in wcounts:
            wcounts[cid] += weights[i]
    scale = n
    wcounts_scaled = {cid: wcounts[cid]*scale for cid in wcounts}
    exp = expected_counts(n)
    std = std_counts(n)
    best_cid = "C1"; best_z = 1e9
    for cid in CLUSTERS:
        z = z_score(wcounts_scaled[cid], exp[cid], std[cid])
        if z < best_z:
            best_z = z; best_cid = cid
    return best_cid

def sector_convergence(seq: list) -> float:
    K = min(12, len(seq))
    if K < 3: return 0.0
    sub = seq[-K:]
    cnt = cluster_counts(sub)
    score = 0.0; pairs = 0
    for cid in CLUSTERS:
        left,right = cluster_neighbors(cid)
        local = cnt[cid] + 0.6*(cnt[left]+cnt[right])/2.0
        score += local; pairs += 1
    score /= max(1.0, K); score /= len(CLUSTERS)
    return max(0.0, min(1.0, score))

def level1_confidence(seq: list, half_life: int, w_z: float, w_coh: float, w_alt: float, w_seq: float) -> Tuple[float, str, Dict[str,float], Dict[str,float]]:
    n = len(seq)
    if n == 0:
        return 0.0, "SEM DADOS", {}, {}
    w = recency_weights(n, half_life=half_life)
    counts = cluster_counts(seq)
    altp = alt_pressure(seq)
    seqp = sequence_pressure(seq)
    coherence = neighbor_coherence(counts)
    scale = n
    wcounts = {cid: 0.0 for cid in CLUSTERS}
    for i,x in enumerate(seq):
        cid = element_cluster(x)
        if cid in wcounts:
            wcounts[cid] += w[i]
    wcounts_scaled = {cid: wcounts[cid]*scale for cid in wcounts}
    exp = expected_counts(n)
    std = std_counts(n)
    z_vals = {cid: z_score(wcounts_scaled[cid], exp[cid], std[cid]) for cid in CLUSTERS}
    min_z = min(z_vals.values()) if z_vals else 0.0
    z_component = 1.0/(1.0 + math.exp( min_z + 0.5 ))
    coh_component = coherence
    alt_score = math.exp(-((altp-0.5)**2)/0.08)
    seq_score = math.exp(-((seqp-0.3)**2)/0.08)
    raw = w_z*z_component + w_coh*coh_component + w_alt*alt_score + w_seq*seq_score
    raw = max(0.0, min(1.0, raw))
    pct = round(100.0*raw, 1)
    status = "FRACO"
    if pct >= 78: status = "FORTE"
    elif pct >= 58: status = "BOM"
    elif pct >= 42: status = "REGULAR"
    debug = {"z_component": z_component, "coherence": coherence, "altp": altp, "seqp": seqp}
    z_debug = z_vals
    return pct, status, debug, z_debug

def proximity_component(seq: list, circle: list, focal_center: int, k_each_side: int = 4) -> float:
    if not seq:
        return 0.0
    window = set(orbitals(circle, focal_center, k_each_side))
    weights = recency_weights(len(seq), half_life=8)
    score = 0.0
    for i,x in enumerate(seq):
        if x in window:
            di = abs(idx_in_circle(circle, x) - idx_in_circle(circle, focal_center))
            di = min(di, len(circle)-di)
            closeness = max(0.0, 1.0 - (di/5.0))
            score += weights[i]*closeness
    return min(1.0, score*3.0)

def forecast_confirmation(circle: list, focal_center: int, seq: list) -> float:
    if len(seq) == 0:
        return 0.0
    prox = proximity_component(seq, circle, focal_center, 4)
    conv = sector_convergence(seq)
    base = 0.6*prox + 0.4*conv
    return max(0.0, min(1.0, base))

# -------------------------------
# COLOR SCHEME
# -------------------------------
DEFAULT_GROUP_A = set([n for n in range(37) if n % 2 == 1])  # "vermelho"
DEFAULT_GROUP_B = set([n for n in range(37) if n % 2 == 0])  # "branco"
DEFAULT_GROUP_B.discard(0)  # 0 => gold

def focus_color(num: int, a_grp: set, b_grp: set) -> str:
    if num == 0:
        return "#D4AF37"  # gold
    if num in a_grp:
        return "#E74C3C"  # red premium
    return "#FFFFFF"      # white

# -------------------------------
# STATE
# -------------------------------
if "sequence" not in st.session_state:
    st.session_state.sequence = []
if "last_mode" not in st.session_state:
    st.session_state.last_mode = "Remapeado (setorizado)"
if "custom_perm" not in st.session_state:
    st.session_state.custom_perm = None

# -------------------------------
# UI
# -------------------------------

st.title("🧭 CCO Analyzer — V2.2 (neutral)")
st.caption("Região provável (±4) em dois níveis — modo setorizado por padrão.")

with st.expander("🔧 Configurações rápidas", expanded=False):
    mode = st.selectbox("Modo de Órbita", ["Remapeado (setorizado)", "Sequencial"], index=0 if st.session_state.last_mode.startswith("Remapeado") else 1)
    perm_txt = st.text_area("Permutação personalizada (37 números 0–36, separados por espaço). Opcional.", height=80, placeholder="ex.: 0 13 32 5 ... 36")
    def parse_perm(s: str):
        s = s.strip()
        if not s: return None
        out = []
        for tok in s.replace(",", " ").split():
            try:
                v = int(tok)
                out.append(v)
            except:
                pass
        if len(out)==37 and sorted(out)==list(range(37)):
            return out
        return None
    custom_perm = parse_perm(perm_txt)
    st.session_state.custom_perm = custom_perm
    st.session_state.last_mode = mode

    # Weights and half-life
    half_life = st.slider("Half-life (recência)", 4, 20, 10, 1)
    w_z = st.slider("Peso: Sub/over (z)", 0.0, 1.0, 0.35, 0.05)
    w_coh = st.slider("Peso: Coerência vizinhos", 0.0, 1.0, 0.30, 0.05)
    w_alt = st.slider("Peso: Alternância", 0.0, 1.0, 0.20, 0.05)
    w_seq = st.slider("Peso: Sequência", 0.0, 1.0, 0.15, 0.05)
    ssum = max(1e-9, w_z+w_coh+w_alt+w_seq)
    w_z, w_coh, w_alt, w_seq = w_z/ssum, w_coh/ssum, w_alt/ssum, w_seq/ssum

    # Color groups
    a_raw = st.text_input("Grupo A (vermelho premium) — opcional", value="")
    b_raw = st.text_input("Grupo B (branco) — opcional", value="")
    def parse_group(s):
        s = s.strip()
        nums = set()
        if not s:
            return None
        for tok in s.replace(",", " ").split():
            try:
                v = int(tok)
                if 0 <= v <= 36:
                    nums.add(v)
            except:
                pass
        return nums
    a_grp = parse_group(a_raw) or set([n for n in range(37) if n % 2 == 1])
    b_grp = parse_group(b_raw) or set([n for n in range(37) if n % 2 == 0]) - {0}

st.markdown("### 1) Carregar base inicial")
bulk = st.text_area("Cole de 20 a 50 valores (0–36), do mais antigo → mais recente:", height=120, placeholder="ex.: 9 15 4 2 4 34 21 ...")
c1, c2 = st.columns(2)
with c1:
    if st.button("Carregar base"):
        vals = []
        for tok in bulk.replace(",", " ").split():
            try:
                v = int(tok)
                if 0 <= v <= 36:
                    vals.append(v)
            except:
                pass
        if len(vals) < 20:
            st.error("Insira pelo menos 20 valores válidos (0–36).")
        else:
            st.session_state.sequence = vals[-max(40,20):]
            st.success(f"Base carregada com {len(st.session_state.sequence)} valores.")
with c2:
    if st.button("Limpar tudo"):
        st.session_state.sequence = []
        st.warning("Sequência limpa.")

st.markdown("---")
st.markdown("### 2) Inserir novo valor (rápido)")
new_val = st.text_input("Novo valor (0–36)", value="", max_chars=2)
if st.button("Adicionar valor"):
    try:
        v = int(new_val.strip())
        if 0 <= v <= 36:
            st.session_state.sequence.append(v)
            st.success(f"Adicionado: {v}")
            st.experimental_rerun()
        else:
            st.error("Valor fora do intervalo 0–36.")
    except:
        st.error("Digite um inteiro entre 0 e 36.")

# Sequência (mais recente primeiro)
if st.session_state.sequence:
    st.markdown("**Sequência (mais recente primeiro):**")
    st.code(" ".join(str(x) for x in reversed(st.session_state.sequence)), language="text")

st.markdown("---")
st.markdown("### 3) Painel de Análise — Região (±4) em dois níveis")

seq = st.session_state.sequence
if len(seq) < 5:
    st.info("Carregue a base (≥20) e/ou insira novos valores para ver a análise.")
else:
    circle = make_circular_order(st.session_state.last_mode, st.session_state.custom_perm)

    w = recency_weights(len(seq), half_life=10)
    focal_cluster = pick_focal_cluster(seq, w)
    focal_center = guide_of(focal_cluster)

    pct1, status1, debug, z_debug = level1_confidence(seq, half_life, w_z, w_coh, w_alt, w_seq)
    prox = proximity_component(seq, circle, focal_center, 4)
    conv = sector_convergence(seq)

    reg_pct = round(100*(0.5*(pct1/100.0) + 0.3*conv + 0.2*prox), 1)
    forecast_pct = round(100*forecast_confirmation(circle, focal_center, seq), 1)
    total_raw = 0.6*(pct1/100.0) + 0.25*prox + 0.15*conv
    total_pct = round(100.0*max(0.0, min(1.0, total_raw)), 1)

    def label_from_pct(p):
        if p >= 78: return "FORTE"
        if p >= 58: return "BOM"
        if p >= 42: return "REGULAR"
        return "FRACO"

    def colored_focus_html(num: int) -> str:
        # a_grp and b_grp from outer scope are not directly available here; recompute defaults
        # but we can approximate: ímpares como "vermelho", pares "branco", 0 "ouro".
        if num == 0:
            color = "#D4AF37"
        elif num % 2 == 1:
            color = "#E74C3C"
        else:
            color = "#FFFFFF"
        return f'<span style="color:{color}; font-weight:700;">{num}</span>'

    st.markdown(f'🎯 **Foco:** {colored_focus_html(focal_center)}', unsafe_allow_html=True)
    st.markdown(f"**⭐ Nível 1 — Confiança da Região (±4):** **{reg_pct}%**  (`{label_from_pct(reg_pct)}`)")
    st.markdown(f"**🧠 Nível 2 — Confirmação Prevista (próximo dado):** **{forecast_pct}%**  (`{label_from_pct(forecast_pct)}`)")
    st.markdown(f"**🔥 Confiança Total (rápida):** **{total_pct}%**  (`{label_from_pct(total_pct)}`)")

    with st.expander(\"Motivos (detalhes técnicos)\", expanded=False):
        zc = round(debug.get('z_component',0.0),3)
        coh = round(debug.get('coherence',0.0),3)
        altp = round(debug.get('altp',0.0),3)
        seqp = round(debug.get('seqp',0.0),3)
        st.write(f\"Sub/over-representação (z): {zc}\")
        st.write(f\"Coerência de vizinhos: {coh}\")
        st.write(f\"Alternância: {altp}\")
        st.write(f\"Sequência: {seqp}\")
        st.write(f\"Proximidade recente ao Foco (±4): {round(prox,3)}\")
        st.write(f\"Convergência de setor (últimos 12): {round(conv,3)}\")

st.markdown(\"---\")
st.caption(\"V2.2 neutra. Este aplicativo apresenta análise de região (±4) em dois níveis sem sugerir ação.\")
