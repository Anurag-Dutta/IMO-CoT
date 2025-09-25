import json
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer

with open('data.json', 'r', encoding='utf-8') as f:
    ref_data = json.load(f)
with open('....json', 'r', encoding='utf-8') as f:
    model_data = json.load(f)

rouge = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
smooth = SmoothingFunction().method1
bleu_scores = []
rougeL_scores = []
for ref, pred in zip(ref_data, model_data):
    ref_steps = ref.get('chain_of_thought', [])
    pred_steps = pred.get('chain_of_thought', [])
    ref_text = ' '.join([step['content'] for step in ref_steps])
    pred_text = ' '.join([step['content'] for step in pred_steps])
    if ref_text and pred_text:
        bleu = sentence_bleu([ref_text.split()], pred_text.split(), smoothing_function=smooth)
        rougeL = rouge.score(ref_text, pred_text)['rougeL'].fmeasure
        bleu_scores.append(bleu)
        rougeL_scores.append(rougeL)

avg_bleu = sum(bleu_scores) / len(bleu_scores) * 100 if bleu_scores else 0
avg_rougeL = sum(rougeL_scores) / len(rougeL_scores) * 100 if rougeL_scores else 0
print(f'BLEU: {avg_bleu:.2f}%')
print(f'ROUGE-L: {avg_rougeL:.2f}%')