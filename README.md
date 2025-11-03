
# CCO Analyzer — V2.2 (neutral)

- Modo padrão **Remapeado (setorizado)** (quase “race”), com permutação customizável.
- **Região (±4) em dois níveis**: 
  - **Nível 1 — Confiança da Região (±4)**
  - **Nível 2 — Confirmação Prevista**
- **Confiança Total** (indicador rápido)
- Foco colorido, auto-refresh, sequência (mais recente primeiro)
- Sliders de pesos e half-life, Convergência de Setor

## Rodar
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
- GitHub + Streamlit Cloud (`app.py`), ou
- HuggingFace Spaces (tipo Streamlit)
