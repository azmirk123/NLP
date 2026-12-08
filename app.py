"""Browser app: Lithuanian procurement title -> CPV division, plus similar past tenders.

Run from the project folder:   streamlit run app.py
Everything the lecturer may want to change live is in the sidebar (model, refusal threshold, number of neighbours).
"""
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))
from predict import Predictor
from cpv_names import name
from recommend import Recommender

st.set_page_config(page_title='Procurement CPV classifier', layout='wide')


@st.cache_resource(show_spinner='Loading model...')
def load_predictor(which):
    p = Predictor(which)
    p.predict('test')          # warm-up: loads the sentence encoder for the improved model
    return p


@st.cache_resource(show_spinner='Building the similar-tender index...')
def load_recommender():
    ins = pd.read_csv(ROOT / 'data' / 'prepared' / 'in_scope.csv'); oos = pd.read_csv(ROOT / 'data' / 'prepared' / 'oos.csv')
    kb = pd.concat([ins[['text', 'label']], oos[['text', 'label']]]).drop_duplicates('text')
    kb['label'] = kb.label.astype(str).str.zfill(2)
    try:
        return Recommender(kb.text, kb.label, mode='hybrid'), 'hybrid (embeddings + characters)'
    except Exception:           # encoder unavailable (offline): characters only
        return Recommender(kb.text, kb.label, use_emb=False), 'character n-grams only (encoder unavailable)'


def read_json(path):
    p = ROOT / 'results' / path
    return pd.read_json(p, typ='series') if p.exists() else None


# ---------------- sidebar ----------------
st.sidebar.title('Settings')
choice = st.sidebar.radio('Classifier', ['improved', 'baseline'], format_func=lambda m: {'improved': 'Improved (embeddings + TF-IDF)', 'baseline': 'Baseline (word TF-IDF)'}[m])
try:
    pred = load_predictor(choice)
except Exception as e:
    st.sidebar.warning(f'The {choice} model could not be loaded ({type(e).__name__}); using the baseline instead.')
    choice = 'baseline'; pred = load_predictor('baseline')
tau = st.sidebar.slider('Refusal threshold τ (answer only if confidence ≥ τ)', 0.05, 0.95, float(round(pred.default_tau, 2)), 0.01, key=f'tau_{choice}')
st.sidebar.caption(f'Default τ = {pred.default_tau} was chosen on training data only.')
k_sim = st.sidebar.slider('Similar tenders to show', 3, 10, 5)
tests_path = ROOT / 'tests' / 'tests_20_input.csv'
examples = pd.read_csv(tests_path, encoding='utf-8-sig') if tests_path.exists() else pd.DataFrame(columns=['test_id', 'input'])
pick = st.sidebar.selectbox('Example inputs (the 20 fixed tests)', ['(type your own)'] + [f'{r.test_id}: {r.input}' for r in examples.itertuples()])
default_text = '' if pick.startswith('(') else pick.split(': ', 1)[1]

# ---------------- main ----------------
st.title('Procurement title → CPV division')
st.caption('Supported input: short Lithuanian procurement titles (English is accepted as an extra through the multilingual encoder, but is less reliable). '
           'The system names one of 15 CPV divisions or says "uncertain".')
tab1, tab2, tab3 = st.tabs(['Classify and find similar tenders', 'Evaluation', 'About and limits'])

with tab1:
    query = st.text_input('Procurement title', value=default_text, key=f'q_{pick}', placeholder='e.g. Biuro popierius')
    if query.strip():
        r = pred.predict(query, tau=tau, k=5)
        c1, c2 = st.columns([3, 2])
        with c1:
            if r['accepted']:
                st.success(f"**Predicted division {r['best_label']}**: {name(r['best_label'])}")
            else:
                st.warning(f"**Uncertain.** Best guess is division {r['best_label']} ({name(r['best_label'])}), but confidence {r['prob']:.2f} is below τ = {tau:.2f}.")
            st.progress(min(1.0, r['prob']), text=f"confidence {r['prob']:.2f} (τ = {tau:.2f})")
        with c2:
            top = pd.DataFrame([{'division': c, 'name': name(c), 'probability': round(p, 3)} for c, p in r['top']])
            st.dataframe(top, hide_index=True, width='stretch')
        st.subheader('Similar past tenders (additional module)')
        rec, rec_mode = load_recommender()
        hits = pd.DataFrame(rec.search(query, k=k_sim))
        hits['division'] = hits.division.map(lambda c: f'{c}: {name(c)}' if c in pred.classes else f'{c} (not a classifier category)')
        hits['similarity'] = hits.similarity.round(3)
        st.dataframe(hits.rename(columns={'text': 'similar title'}), hide_index=True, width='stretch')
        st.caption(f'Retriever: {rec_mode}. Titles are in Lithuanian, as in the source data.')
    else:
        st.info('Type a title or pick an example in the sidebar.')

with tab2:
    base, imp, rec_m = read_json('baseline_metrics.json'), read_json('improved_metrics.json'), read_json('recommender_metrics.json')
    if base is not None and imp is not None:
        st.subheader('Held-out test (166 texts, 15 classes)')
        st.dataframe(pd.DataFrame({'model': ['Baseline: word TF-IDF', f"Improved: {imp['chosen_variant']}"],
                                   'macro-F1': [round(base['held_out_test']['macro_f1'], 3), round(imp['held_out_test']['macro_f1'], 3)],
                                   'accuracy': [round(base['held_out_test']['accuracy'], 3), round(imp['held_out_test']['accuracy'], 3)],
                                   'grouped 5-fold CV macro-F1': [round(base['grouped_cv_macro_f1']['mean'], 3), round(imp['grouped_cv_macro_f1_all_in_scope']['mean'], 3)]}),
                     hide_index=True, width='stretch')
        if (ROOT / 'results' / 'ablation_table.csv').exists():
            st.caption('Ablation (variant chosen by training-only cross-validation)')
            st.dataframe(pd.read_csv(ROOT / 'results' / 'ablation_table.csv'), hide_index=True, width='stretch')
        cm = ROOT / 'results' / 'improved_confusion_matrix.png'
        if cm.exists():
            st.image(str(cm), caption='Confusion matrix of the improved model (held-out test)', width=520)
    else:
        st.info('Run baseline.py and improved.py first to create the metrics.')
    if rec_m is not None:
        st.subheader('Similar-tender recommender (own evaluation)')
        st.dataframe(pd.DataFrame({m: rec_m[m] for m in ['char', 'emb', 'hybrid']}).T, width='stretch')
    res = ROOT / 'results' / 'results.csv'
    if res.exists():
        st.subheader('The 20 fixed tests')
        t = pd.read_csv(res, encoding='utf-8-sig')
        st.dataframe(t[['test_id', 'test_group', 'input', 'expected', 'baseline_output', 'improved_output', 'baseline_pass', 'improved_pass']], hide_index=True, width='stretch')

with tab3:
    st.markdown("""
**Data.** Lithuanian public-procurement titles (data.gov.lt, supplied H06 package, CC BY 4.0). Cleaned and de-duplicated; 15 CPV divisions with at least 20 distinct texts are classified.
**Methods.** Baseline: word TF-IDF + logistic regression. Improved: multilingual sentence embeddings + word/character TF-IDF + logistic regression.
**Refusal.** The system answers only when the top probability reaches τ; otherwise it says "uncertain".
**Known limits.** Titles are very short and sometimes cut off; small classes are unreliable; a confident wrong answer is possible for inputs whose words resemble a covered category (e.g. buying electricity looks like "electrical machinery"); some categories overlap (protective gloves can be clothing or medical).
""")
