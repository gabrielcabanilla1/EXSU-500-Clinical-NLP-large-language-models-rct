import os
import re
import traceback
import unicodedata

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

import gradio as gr
import pysbd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.environ.get('MODEL_DIR', 'model')
CLASSES = ['BACKGROUND', 'OBJECTIVE', 'METHODS', 'RESULTS', 'CONCLUSIONS']
MAX_LENGTH = 256
MAX_CHARACTERS = 12000
MAX_SENTENCES = 60
BATCH_SIZE = 8
LOW_CONFIDENCE = 0.60
TOP_WORDS = 3
REPOSITORY_URL = 'https://github.com/gabrielcabanilla1/EXSU-500-Clinical-NLP-large-language-models-rct'

NOTICE = (
    '<div class="prototype-notice" style="border:3px solid #b42318;background:#fef3f2;color:#7a271a;'
    'padding:12px 16px;border-radius:8px;font-size:1.05em;">'
    '<strong style="color:#7a271a;">Course prototype for research and educational purposes only.</strong> '
    'This tool is <strong style="color:#7a271a;">not a medical device</strong> and is '
    '<strong style="color:#7a271a;">not for clinical use</strong>. '
    'Do not use its output to make decisions about patients or treatments.</div>'
)

HEADINGS = [
    'background', 'backgrounds', 'introduction', 'context', 'rationale', 'importance', 'objective', 'objectives',
    'aim', 'aims', 'purpose', 'goal', 'goals', 'hypothesis', 'methods', 'method', 'materials and methods',
    'methods and materials', 'patients and methods', 'subjects and methods', 'design', 'study design',
    'setting', 'settings', 'design, setting, and participants', 'participants', 'patients', 'subjects',
    'population', 'intervention', 'interventions', 'measurements', 'main outcome measures',
    'main outcomes and measures', 'outcome measures', 'outcomes', 'results', 'result', 'findings',
    'conclusions', 'conclusion', 'conclusions and relevance', 'interpretation', 'discussion', 'implications',
    'significance', 'trial registration', 'clinical trial registration', 'registration', 'funding',
    'level of evidence',
]
_heading_alternatives = '|'.join(re.escape(h) for h in sorted(HEADINGS, key=len, reverse=True))
LINE_HEADING = re.compile(r'(?im)^[ \t]*(?:' + _heading_alternatives + r')[ \t]*[:.–—-][ \t]*')
CAPS_HEADING = re.compile(r'\b(?:' + _heading_alternatives.upper() + r')\s*:\s*')

tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
for parameter in model.parameters():
    parameter.requires_grad_(False)
if model.config.num_labels != len(CLASSES):
    raise ValueError(f'The model in {MODEL_DIR} has {model.config.num_labels} outputs, expected {len(CLASSES)}')
segmenter = pysbd.Segmenter(language='en', clean=False)


def normalise(text):
    text = unicodedata.normalize('NFC', text)
    return ' '.join(text.split())


def split_abstract(raw_text):
    without_headings = CAPS_HEADING.sub(' ', LINE_HEADING.sub('', raw_text))
    removed = without_headings != raw_text
    sentences = [normalise(s) for s in segmenter.segment(normalise(without_headings))]
    sentences = [s for s in sentences if re.search(r'[A-Za-z]', s)]
    return sentences, removed


def context_strings(sentences):
    n = len(sentences)
    return [f'sentence {i + 1} of {n} . previous: {sentences[i - 1] if i > 0 else "none"} '
            f'next: {sentences[i + 1] if i < n - 1 else "none"}' for i in range(n)]


def supporting_words(encoding, row, sentence, scores):
    totals = {}
    for position, (sequence, word) in enumerate(zip(encoding.sequence_ids(row), encoding.word_ids(row))):
        if sequence == 0 and word is not None:
            totals[word] = totals.get(word, 0.0) + float(scores[position])
    words = []
    for word, score in totals.items():
        span = encoding.word_to_chars(row, word, sequence_index=0)
        if span is None:
            continue
        text = sentence[span.start:span.end]
        if re.search(r'[A-Za-z]', text):
            words.append((span.start, span.end, text, score))
    return words


def classify(sentences):
    contexts = context_strings(sentences)
    results = []
    embeddings = model.get_input_embeddings()
    for start in range(0, len(sentences), BATCH_SIZE):
        batch_sentences, batch_contexts = sentences[start:start + BATCH_SIZE], contexts[start:start + BATCH_SIZE]
        encoding = tokenizer(batch_sentences, batch_contexts, truncation='longest_first', max_length=MAX_LENGTH,
                             padding=True, return_tensors='pt')
        inputs = embeddings(encoding['input_ids']).detach().requires_grad_(True)
        logits = model(inputs_embeds=inputs, attention_mask=encoding['attention_mask']).logits
        probabilities = torch.softmax(logits, dim=-1)
        predicted = probabilities.argmax(dim=-1)
        model.zero_grad()
        logits.gather(1, predicted[:, None]).sum().backward()
        token_scores = (inputs.grad * inputs).sum(dim=-1).detach()
        for row, sentence in enumerate(batch_sentences):
            words = supporting_words(encoding, row, sentence, token_scores[row])
            results.append({'sentence': sentence,
                            'probabilities': probabilities[row].detach().tolist(),
                            'predicted': CLASSES[int(predicted[row])],
                            'words': words})
    return results


def word_heatmap(result):
    words = result['words']
    positive = [score for *_, score in words if score > 0]
    scale = max(positive) if positive else 1.0
    pieces, cursor, sentence = [], 0, result['sentence']
    for start, end, _, score in sorted(words):
        if start > cursor:
            pieces.append((sentence[cursor:start], None))
        pieces.append((sentence[start:end], round(max(score, 0.0) / scale, 3) if score > 0 else None))
        cursor = end
    if cursor < len(sentence):
        pieces.append((sentence[cursor:], None))
    return pieces


STOPWORDS = {'a', 'an', 'the', 'to', 'at', 'of', 'in', 'on', 'and', 'or', 'for', 'with', 'by', 'is', 'was',
             'were', 'be', 'been', 'as', 'that', 'this', 'from', 'are', 'it', 'its', 'we', 'our'}


def top_words(result):
    ranked = sorted((w for w in result['words'] if w[3] > 0 and w[2].lower() not in STOPWORDS),
                    key=lambda w: -w[3])
    seen, chosen = set(), []
    for _, _, text, _ in ranked:
        if text.lower() not in seen:
            seen.add(text.lower())
            chosen.append(text)
        if len(chosen) == TOP_WORDS:
            break
    return ', '.join(chosen)


def sentence_choices(results):
    return [f'{i + 1}. {r["sentence"][:80]}{"…" if len(r["sentence"]) > 80 else ""}' for i, r in enumerate(results)]


def explain_sentence(choice, results):
    if not results or not choice:
        return None, None
    try:
        index = int(choice.split('.', 1)[0]) - 1
        result = results[index]
    except (ValueError, IndexError):
        return None, None
    return dict(zip(CLASSES, result['probabilities'])), word_heatmap(result)


EMPTY = ([], [], 'Paste the abstract of a randomised controlled trial, then press **Label sentences**.',
         gr.update(choices=[], value=None), None, None, [])


def label_abstract(raw_text):
    try:
        if not isinstance(raw_text, str) or not raw_text.strip():
            return EMPTY
        notes = []
        if len(raw_text) > MAX_CHARACTERS:
            raw_text = raw_text[:MAX_CHARACTERS]
            notes.append(f'The text was longer than {MAX_CHARACTERS:,} characters; only the beginning was used.')
        sentences, removed = split_abstract(raw_text)
        if not sentences:
            return ([], [], 'No sentences with words were found. Paste the text of an abstract in English.',
                    gr.update(choices=[], value=None), None, None, [])
        if len(sentences) > MAX_SENTENCES:
            sentences = sentences[:MAX_SENTENCES]
            notes.append(f'Only the first {MAX_SENTENCES} sentences were labelled.')
        if removed:
            notes.append('Section headings such as "METHODS:" were removed before labelling, so the model '
                         'only sees the sentences themselves.')
        if len(sentences) < 3:
            notes.append('The model was trained on whole abstracts (usually 6 to 15 sentences); with very '
                         'short input its predictions are less reliable.')
        results = classify(sentences)
        highlighted, table = [], []
        for i, r in enumerate(results):
            ranked = sorted(zip(CLASSES, r['probabilities']), key=lambda pair: -pair[1])
            confidence = ranked[0][1]
            highlighted.append((r['sentence'] + ' ', r['predicted']))
            flag = ' (low)' if confidence < LOW_CONFIDENCE else ''
            table.append([i + 1, r['predicted'], f'{confidence:.0%}{flag}', f'{ranked[1][0]} ({ranked[1][1]:.0%})',
                          r['sentence'], top_words(r)])
        low = sum(1 for row in table if row[2].endswith('(low)'))
        if low:
            notes.append(f'{low} sentence(s) have a confidence below {LOW_CONFIDENCE:.0%}; read those labels '
                         'with extra caution.')
        hesitant = 0
        for r in results:
            first, second = sorted(zip(CLASSES, r['probabilities']), key=lambda pair: -pair[1])[:2]
            if {first[0], second[0]} == {'BACKGROUND', 'OBJECTIVE'} and first[1] < 0.80:
                hesitant += 1
        if hesitant:
            notes.append('Some sentences hesitate between BACKGROUND and OBJECTIVE, the pair the model confuses '
                         'most often (see "How to read the results" below).')
        message = '\n'.join(f'- {n}' for n in notes) if notes else f'{len(results)} sentences labelled.'
        choices = sentence_choices(results)
        probabilities, heatmap = explain_sentence(choices[0], results)
        return (highlighted, table, message, gr.update(choices=choices, value=choices[0]),
                probabilities, heatmap, results)
    except Exception:
        traceback.print_exc()
        return ([], [], 'Something went wrong while labelling this text. Please try a shorter or simpler abstract.',
                gr.update(choices=[], value=None), None, None, [])


EXAMPLES = [
    'Physical inactivity is common among adults recovering from cancer treatment and is associated with '
    'persistent fatigue. Few trials have tested home-based programmes that can be followed without supervision. '
    'We aimed to evaluate whether a 12-week home-based walking programme reduces fatigue in adults who have '
    'completed chemotherapy. In this randomised controlled trial, 120 adults were assigned to the walking '
    'programme or to usual care. The primary outcome was fatigue at 12 weeks, measured with a validated '
    'questionnaire. Fatigue improved more in the walking group than in the usual care group (mean difference '
    '4.1 points, 95% CI 1.8 to 6.4). No serious adverse events were reported. A simple home-based walking '
    'programme reduced fatigue after chemotherapy and could be offered as part of routine follow-up.',
    'BACKGROUND: Children with asthma often miss school during the winter months.\n'
    'OBJECTIVE: To test whether text-message reminders improve adherence to inhaled corticosteroids.\n'
    'METHODS: Families of 200 children aged 6 to 12 years were randomly assigned to daily text-message '
    'reminders or to standard care for 6 months. Adherence was measured with electronic inhaler monitors.\n'
    'RESULTS: Median adherence was 72% with reminders and 55% with standard care (p < 0.001). The number of '
    'school days missed did not differ between groups.\n'
    'CONCLUSIONS: Text-message reminders improved adherence but did not reduce missed school days.',
]

CSS = ('.prototype-notice, .prototype-notice * {color: #7a271a !important;} '
       '#notice-bar {position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; margin: 0;} '
       '#notice-bar > div {border-radius: 0; margin: 0;} '
       '.gradio-container {padding-bottom: 90px !important;}')

PIN_NOTICE_JS = """
() => {
  if (window.self === window.top) return;
  let pinned = false;
  const pin = () => {
    const resizer = window.parentIFrame;
    if (pinned || !resizer || typeof resizer.getPageInfo !== 'function') return pinned;
    pinned = true;
    resizer.getPageInfo((page) => {
      const bar = document.getElementById('notice-bar');
      if (!bar || !page) return;
      const visibleBottom = page.scrollTop + (page.windowHeight || page.clientHeight) - page.offsetTop;
      const top = Math.max(0, Math.min(visibleBottom, window.innerHeight) - bar.offsetHeight);
      bar.style.top = top + 'px';
      bar.style.bottom = 'auto';
    });
    return true;
  };
  if (!pin()) {
    window.addEventListener('gradio:iframe-resizer-ready', pin);
    let tries = 0;
    const timer = setInterval(() => {
      tries += 1;
      if (pin() || tries > 120) clearInterval(timer);
    }, 500);
  }
}
"""

COLOURS = {'BACKGROUND': '#9e9e9e', 'OBJECTIVE': '#f4a261', 'METHODS': '#2a9d8f', 'RESULTS': '#457b9d',
           'CONCLUSIONS': '#8e6bbf'}

HOW_TO_READ = """
**How to read the results**

- **Predicted role and confidence.** Each sentence gets the role with the highest probability. The confidence
  is that probability. On the validation split the model was slightly overconfident (expected calibration
  error 0.028): a confidence of 90% does not mean exactly a 90% chance of being right.
- **Words that supported the prediction.** A gradient × input saliency score shows which words of the sentence
  pushed the model most towards the predicted role. Saliency is an approximation and does not prove what the
  model "understood"; the neighbouring sentences and the position in the abstract also influence the result.
- **BACKGROUND vs. OBJECTIVE.** These two roles cause most errors (61% of validation errors). In a review of 50
  such errors by three independent reviewers, about two thirds followed the heading convention chosen by the
  abstract's authors rather than being clear model mistakes.
- **Performance.** On the official test split of PubMed 20k RCT the model reached a macro-F1 of 0.886 (95% CI
  0.880–0.893). F1 is above 0.96 for METHODS, RESULTS and CONCLUSIONS, 0.82 for BACKGROUND and 0.70 for
  OBJECTIVE.
- **Where it should not be used.** The model was trained only on English abstracts of randomised controlled
  trials. It has not been validated on other study designs, full texts, clinical notes or other languages.
"""

ABOUT = f"""
# Sentence roles in RCT abstracts

Paste the abstract of a randomised controlled trial. The model labels each sentence as **BACKGROUND**,
**OBJECTIVE**, **METHODS**, **RESULTS** or **CONCLUSIONS**, gives its confidence, and shows which words
supported each prediction.

Model: PubMedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`) fine-tuned by our team on
PubMed 20k RCT (Dernoncourt & Lee, 2017), with each sentence read together with its position and its
neighbouring sentences. EXSU 500 team project, McGill University, Fall 2026.
Code, data instructions and model card: [GitHub repository]({REPOSITORY_URL}).
"""

with gr.Blocks(title='Sentence roles in RCT abstracts (course prototype)') as demo:
    gr.HTML(NOTICE)
    gr.Markdown(ABOUT)
    results_state = gr.State([])
    abstract = gr.Textbox(label='Abstract (English, randomised controlled trial)', lines=10,
                          placeholder='Paste an abstract here…')
    with gr.Row():
        run_button = gr.Button('Label sentences', variant='primary')
        clear_button = gr.Button('Clear')
    gr.Examples(examples=[[e] for e in EXAMPLES], inputs=[abstract],
                label='Fictional examples written for this demonstration (not from any real study)')
    messages = gr.Markdown()
    highlighted = gr.HighlightedText(label='Predicted role of each sentence', color_map=COLOURS,
                                     show_legend=True, combine_adjacent=False)
    table = gr.Dataframe(headers=['#', 'Predicted role', 'Confidence', 'Runner-up', 'Sentence',
                                  'Words that most supported the prediction'],
                         datatype=['number', 'str', 'str', 'str', 'str', 'str'], wrap=True, interactive=False,
                         column_widths=['4%', '14%', '12%', '15%', '40%', '15%'], label='Predictions')
    gr.Markdown('### Explain one sentence')
    sentence_picker = gr.Dropdown(choices=[], label='Sentence', interactive=True)
    with gr.Row():
        probabilities = gr.Label(num_top_classes=len(CLASSES), label='Probability of each role')
        heatmap = gr.HighlightedText(label='Saliency: darker words pushed the model more towards its prediction',
                                     show_legend=False, combine_adjacent=False)
    gr.Markdown(HOW_TO_READ)
    gr.HTML(NOTICE, elem_id='notice-bar')

    outputs = [highlighted, table, messages, sentence_picker, probabilities, heatmap, results_state]
    run_button.click(label_abstract, inputs=abstract, outputs=outputs)
    abstract.submit(label_abstract, inputs=abstract, outputs=outputs)
    clear_button.click(lambda: ('',) + EMPTY, outputs=[abstract] + outputs)
    sentence_picker.change(explain_sentence, inputs=[sentence_picker, results_state],
                           outputs=[probabilities, heatmap])

if __name__ == '__main__':
    demo.queue(max_size=20).launch(css=CSS, js=PIN_NOTICE_JS)
